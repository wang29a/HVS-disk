"""Validate archived B inputs, freeze five batches, and prepare live-set GT."""

import argparse
import json
from pathlib import Path
import shutil
import struct

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_laion2m_pq_round3 import protected_layout
from run_smoke import execute, write

FULL = 10_642_155
INITIAL = 10_142_155
ROUNDS = 5
INSERT_BATCH = 100_000
SEED = 20261201


def verify(root, manifest, name):
    src = root / name
    want = manifest[name]
    if src.stat().st_size != want["bytes"] or digest(src) != want["sha256"]:
        raise RuntimeError("archived input identity mismatch: "+str(src))
    return src


def prepare_layout(args, root, graph, n, manifest):
    saved = root / graph
    saved.mkdir()
    raw_graph = verify(args.archive, manifest, "graphs/"+graph+"/float-graph.bin")
    raw_meta = verify(args.archive, manifest, "graphs/"+graph+"/full.meta")
    connectivity = json.loads(verify(args.archive, manifest, "graphs/"+graph+"/packed/connectivity.json").read_text())
    log = saved/"pack.log"
    execute(log,[args.packer,raw_graph,raw_meta,saved/"graph.pages",saved/"index.meta"],None)
    pack = json.loads(log.read_text().splitlines()[-1])
    header = struct.unpack_from("<5IQI", (saved/"index.meta").read_bytes())
    if header != (n,512,512,40,2,25,connectivity["entries"]) or pack["edges"]!=connectivity["edges"]:
        raise RuntimeError("packing changed the archived B graph dimensions, degrees or entries")
    src = saved/"id.pq"
    codes = [matrix(args.archive/"shared"/(s+"_pq_compressed.bin"),"u1") for s in ("emb","loc")]
    with src.open("wb") as out:
        for first in range(0,n,16384):
            np.concatenate([axis[first:min(first+16384,n)] for axis in codes],axis=1).tofile(out)
        out.write(bytes((-n)%32*128))
    bfs = saved/"bfs"
    protected_layout(saved,src,bfs,page_slots=32)
    mapping = json.loads((bfs/"identity.json").read_text())
    if n-mapping["entry_reachable"]!=connectivity["unreachable"]:
        raise RuntimeError("packed graph changed reachability")
    (bfs/"pq.pages").replace(saved/"pq.pages")
    (bfs/"positions.u32").replace(saved/"positions.u32")
    src.unlink()
    for file in ("emb_pq_pivots.bin","loc_pq_pivots.bin"):
        shutil.copyfile(args.archive/"shared"/file,saved/file)
    coords = np.memmap(args.archive/"shared/xy.pages",mode="r",dtype="<f4",shape=(FULL,1024))
    center = np.sum(coords[:n],axis=0,dtype="f8")
    write_matrix(saved/"centers.bin", (center/n).astype("<f4").reshape(1,-1))
    with (saved/"center.sum").open("wb") as f:
        f.write(struct.pack("<III",1024,n,0))
        center.astype("<f8").tofile(f)
    write(saved,"identity",dict(n=n,connectivity=connectivity,layout=mapping,
          hashes={p.name:digest(p) for p in saved.iterdir() if p.is_file()}))


def freeze(root, coords):
    n = FULL
    rng = np.random.RandomState(SEED)
    live = np.ones(FULL,bool)
    death = np.full(FULL,ROUNDS+1,dtype="u1")
    batches=[]
    for i in range(1,ROUNDS+1):
        ids = np.flatnonzero(live)
        removed = rng.choice(ids,size=n//100,replace=False).astype("<u4")
        n -= len(removed)
        live[removed]=False
        death[removed]=i
        write_matrix(root/("delete-%02d.bin"%i), removed.reshape(-1,1))
        start=INITIAL+(i-1)*INSERT_BATCH
        for field,off in (("x",0),("y",512)):
            write_matrix(root/("insert-%02d-%s.bin"%(i,field)),coords[start:start+INSERT_BATCH,off:off+512])
        batches.append(dict(batch=i,delete=len(removed),delete_remaining=n,insert=INSERT_BATCH,insert_extent=start+INSERT_BATCH))
    write(root,"trajectory",dict(seed=SEED,deletion_selection="floor(1% of current live)",
          insertion_selection="fixed original row order",batches=batches,
          sha256={p.name:digest(p) for p in root.glob("*.bin")}))
    return death


def cohorts(root, archive, tune):
    paths = {"report":archive/"shared","tune":tune}
    seen=set()
    for label,source in paths.items():
        ids=[int(n) for n in (source/"query-original-ids.txt").read_text().split()]
        if len(ids)!=500 or len(set(ids))!=len(ids) or seen.intersection(ids):
            raise RuntimeError("report and tune cohorts are not disjoint 500-query sets")
        seen.update(ids)
        for i in range(1,ROUNDS+1):
            for op in ("insert","delete"):
                if label=="tune" and i!=ROUNDS:
                    continue
                d=root/("%s-%s-%02d"%(op,label,i))
                d.mkdir()
                for field,axis in (("x","img"),("y","text")):
                    shutil.copyfile(source/("query_%s_emb.fvecs"%axis),d/(field+".bin"))
                (d/"query-original-ids.txt").write_text("\n".join(map(str,ids))+"\n")
                if op=="insert":
                    end=INITIAL+i*INSERT_BATCH
                    for alpha in ALPHAS if i==ROUNDS else (0.5,):
                        shutil.copyfile(source/("gt-%d-%s.bin"%(end,alpha)),d/("gt-%s.bin"%alpha))


def delete_truth(root, coords, death):
    descriptors=[]
    for label in ("report","tune"):
        path=root/("delete-%s-05"%label)
        qx,qy=(matrix(path/(field+".bin"),"<f4").astype("f8") for field in ("x","y"))
        goals=[]
        for i in range(1,ROUNDS+1):
            if label=="tune" and i!=ROUNDS:
                continue
            for alpha in ALPHAS if i==ROUNDS else (0.5,):
                goals.append((i,alpha,np.full((len(qx),10),np.inf),np.full((len(qx),10),FULL,dtype="<u4")))
        descriptors.append((label,qx,qy,goals))

    def dd(q, v, vn):
        sq=np.einsum("ij,ij->i",q,q)[:,None]+vn-2*(q@v.T)
        return np.sqrt(np.maximum(sq,0,out=sq),out=sq)

    for start in range(0,FULL,32768):
        stop=min(start+32768,FULL)
        x,y=(np.ascontiguousarray(coords[start:stop,j:j+512],dtype="f8") for j in (0,512))
        nx,ny=(np.einsum("ij,ij->i",v,v) for v in (x,y))
        local={i:np.flatnonzero(death[start:stop]>i) for i in range(1,ROUNDS+1)}
        for _,qx,qy,goals in descriptors:
            for q in range(0,len(qx),16):
                dx,dy=dd(qx[q:q+16],x,nx),dd(qy[q:q+16],y,ny)
                scores={}
                for i,a,vals,ids in goals:
                    if a not in scores:
                        scores[a]=a*dx+(1-a)*dy
                    cols=local[i]
                    data=scores[a][:,cols]
                    kth=np.partition(data,9,axis=1)[:,9]
                    for j,row in enumerate(data):
                        bound=min(kth[j],vals[q+j,-1])
                        selected=np.flatnonzero(row<=bound)
                        if not len(selected):
                            continue
                        cand_ids=np.concatenate([ids[q+j],(cols[selected]+start).astype("<u4")])
                        cand_vals=np.concatenate([vals[q+j],row[selected]])
                        best=np.lexsort((cand_ids,cand_vals))[:10]
                        ids[q+j]=cand_ids[best]
                        vals[q+j]=cand_vals[best]
        if start//32768%8==0:
            print("delete GT scanned {:,}/{:,} vectors".format(stop,FULL),flush=True)
    for label,_,_,goals in descriptors:
        for i,a,vals,ids in goals:
            if not np.all(np.isfinite(vals)) or np.any(death[ids]<=i):
                raise RuntimeError("delete ground truth contains ineligible rows")
            write_matrix(root/("delete-%s-%02d"%(label,i))/("gt-%s.bin"%a),ids)


def run(args):
    root=args.output/"inputs"
    root.mkdir()
    stamp=json.loads(args.manifest.read_text())["artifacts"]
    write(args.output,"prep-status",dict(state="VERIFYING_ARCHIVES"))
    for f in ("xy.pages","emb_pq_compressed.bin","loc_pq_compressed.bin","emb_pq_pivots.bin","loc_pq_pivots.bin"):
        verify(args.archive,stamp,"shared/"+f)
    coord = np.memmap(args.archive/"shared/xy.pages",mode="r",dtype="<f4",shape=(FULL,1024))
    death=freeze(root,coord)
    cohorts(root,args.archive,args.tune)
    for graph,n in (("full",FULL),("initial",INITIAL)):
        write(args.output,"prep-status",dict(state="PACKING_ARCHIVED_B",graph=graph))
        prepare_layout(args,root,graph,n,stamp)
    write(args.output,"prep-status",dict(state="DELETION_TRUTH"))
    delete_truth(root,coord,death)
    hashes={str(p.relative_to(root)):digest(p) for p in root.glob("*/*.bin") if p.parent.name not in ("initial","full")}
    write(root,"truth-identity",dict(files=hashes,source=str(args.archive),tune=str(args.tune)))
    write(args.output,"prep-status",dict(state="READY"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("output","archive","manifest","tune","packer"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    try:
        run(args)
    except Exception as exc:
        write(args.output,"prep-status",dict(state="STOPPED",error=str(exc)))
        raise
