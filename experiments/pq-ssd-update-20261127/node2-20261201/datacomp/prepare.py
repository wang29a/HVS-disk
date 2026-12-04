"""Verify official DataComp small shards and freeze a paired-vector split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as parquet

from prepare_smoke import digest, write_matrix
from run_smoke import write
from run_steady_quality import state

ROWS = 12_800_000
INITIAL = 9_500_000
INSERTS = 500_000
QUERY = 1000
SEED = 20261203
BATCH = 32768


def scan(pool, out, scratch):
    records = [json.loads(line)["result"] for line in (pool/"manifest.jsonl").read_text().splitlines()]
    if len(records) != 26 or len({r["shard"] if "shard" in r else r["files"]["npz"]["path"] for r in records}) != 26:
        raise RuntimeError("unexpected source catalogue size")
    records.sort(key=lambda r:r["files"]["npz"]["path"])
    if sum(r["rows"] for r in records) != ROWS or len({r["revision"] for r in records}) != 1:
        raise RuntimeError("unexpected source pool identity")
    raw = np.memmap(scratch/"pair.f16",mode="w+",dtype="<u2",shape=(ROWS,1024))
    hashes = np.memmap(scratch/"pair.sha256",mode="w+",dtype="S32",shape=(ROWS,))
    valid = np.empty(ROWS,dtype=bool)
    offset,stats = 0,[]
    for number,r in enumerate(records,1):
        files=r["files"]
        n=r["rows"]
        source,meta=(Path(files[ext]["path"]) for ext in ("npz","parquet"))
        state(SimpleNamespace(output=out),"VERIFY_SHARD",shard=source.stem,completed=number-1)
        for ext,p in (("npz",source),("parquet",meta)):
            info=files[ext]
            if not p.is_file():
                write(out,"input-error",dict(shard=source.stem,missing_rows=n,file=str(p)))
                raise RuntimeError(f"missing verified source: {p}")
            if not info["official_sha256_verified"] or p.stat().st_size != info["bytes"] or digest(p)!=info["sha256"]:
                write(out,"input-error",dict(shard=source.stem,unusable_rows=n,file=str(p)))
                raise RuntimeError(f"source integrity failure: {p}")
        table=parquet.ParquetFile(meta)
        if table.metadata.num_rows != n:
            raise RuntimeError("feature rows lost alignment with Parquet")
        with np.load(source,allow_pickle=False) as z:
            a,b=(z[key] for key in ("b32_img","b32_txt"))
            if any(x.shape!=(n,512) or x.dtype!=np.dtype("<f2") for x in (a,b)):
                write(out,"input-error",dict(shard=source.stem,unusable_rows=n,file=str(source)))
                raise RuntimeError("unexpected B/32 vector shape or dtype")
            invalid=0
            zero=0
            for start in range(0,n,BATCH):
                end=min(start+BATCH,n)
                f=np.concatenate((a[start:end],b[start:end]),axis=1)
                finite=np.isfinite(f).all(axis=1)
                nonzero=np.any(f[:,:512]!=0,axis=1)&np.any(f[:,512:]!=0,axis=1)
                invalid+=int((~finite).sum())
                zero+=int((finite&~nonzero).sum())
                words=f.view("<u2")
                words[(words&0x7fff)==0]=0
                first,last=offset+start,offset+end
                raw[first:last]=words
                hashes[first:last]=[hashlib.sha256(row).digest() for row in words]
                valid[first:last]=finite&nonzero
        stats.append(dict(shard=source.stem,first_global_row=offset,rows=n,source_revision=r["revision"],
                          npz_sha256=files["npz"]["sha256"],parquet_sha256=files["parquet"]["sha256"],
                          invalid_nonfinite=invalid,invalid_zero=zero,fields=table.schema_arrow.names))
        offset+=n
        write(out,"shard-audit",stats)
    raw.flush()
    hashes.flush()
    valid.tofile(out/"valid.bool")
    return raw,hashes,valid,stats


def dedup(out, raw, hashes, valid):
    candidates=np.flatnonzero(valid).astype("<u4")
    digest_order=np.argsort(hashes[candidates].view("V32"),kind="stable")
    order=candidates[digest_order]
    match=hashes[order[1:]]==hashes[order[:-1]]
    pairs=np.flatnonzero(match)
    for start in range(0,len(pairs),BATCH):
        indexes=pairs[start:start+BATCH]
        if not np.array_equal(raw[order[indexes]],raw[order[indexes+1]]):
            raise RuntimeError("equal hashes contain unequal paired features")
    keep=np.append(True,~match)
    retained=np.sort(order[keep])
    group_start=np.flatnonzero(keep)
    groups=np.diff(np.append(group_start,len(order)))
    repeats=groups>1
    representative=np.repeat(order[group_start],groups)
    removed=np.stack((order[~keep],representative[~keep]),axis=1)
    write_matrix(out/"duplicates-row-to-retained.bin",removed.astype("<u4",copy=False))
    retained.tofile(out/"retained-rows.u32")
    groups_summary=dict(groups=int(repeats.sum()),rows=int(groups[repeats].sum()),
                        removed=len(removed),largest=int(groups[repeats].max(initial=0)),
                        histogram={str(k):int(v) for k,v in sorted(Counter(groups[repeats]).items())})
    return retained,groups_summary


def vectors(directory, ids, raw):
    directory.mkdir()
    with (directory/"x.bin").open("wb") as x, (directory/"y.bin").open("wb") as y:
        x.write(struct.pack("<2I",len(ids),512))
        y.write(struct.pack("<2I",len(ids),512))
        for start in range(0,len(ids),BATCH):
            f=raw[ids[start:start+BATCH]].view("<f2").astype("<f4")
            np.ascontiguousarray(f[:,:512]).tofile(x)
            np.ascontiguousarray(f[:,512:]).tofile(y)


def main(pool,out,scratch):
    raw,hashes,valid,shards=scan(pool,out,scratch)
    scope=SimpleNamespace(output=out)
    state(scope,"DEDUPLICATING")
    retained,repeats=dedup(out,raw,hashes,valid)
    fields=sorted({f for r in shards for f in r["fields"]})
    stats=dict(total_rows=ROWS,missing_rows=0,nonfinite_rows=sum(r["invalid_nonfinite"] for r in shards),
               zero_vector_rows=sum(r["invalid_zero"] for r in shards),valid_pairs=int(valid.sum()),
               unique_pairs=len(retained),duplicates=repeats,nsfw_fields=[x for x in fields if "nsfw" in x.lower()],
               parquet_fields=fields,source_dtype="float16",output_dtype="float32",
               source_revision=shards[0]["source_revision"])
    write(out,"data-audit",stats)
    if len(retained) < INITIAL+INSERTS+2*QUERY:
        raise RuntimeError("pool has fewer than 10,002,000 valid deduplicated pairs")
    rng=np.random.Generator(np.random.PCG64(SEED))
    pool_order=rng.permutation(retained)
    limits=(INITIAL,INITIAL+INSERTS,INITIAL+INSERTS+QUERY,INITIAL+INSERTS+2*QUERY)
    ids=dict(zip(("initial","insert","tune","report"),np.split(pool_order[:limits[-1]],limits[:-1])))
    frozen=out/"frozen"
    frozen.mkdir()
    files={}
    for role,value in ids.items():
        state(scope,"MATERIALIZING_SPLIT",part=role,points=len(value))
        target=frozen/role
        vectors(target,value,raw)
        value.tofile(target/"source-rows.u32")
        files[role]={p.name:digest(p) for p in sorted(target.iterdir())}
    write(out,"split-identity",dict(seed=SEED,source_dtype="float16",output_dtype="float32",
                                   points={role:len(ids[role]) for role in ids},unused=len(retained)-limits[-1],
                                   files=files,duplicate_members_sha256=digest(out/"duplicates-row-to-retained.bin")))
    state(scope,"DATA_READY")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("pool","out","scratch"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    try:
        main(args.pool,args.out,args.scratch)
    except Exception as error:
        state(SimpleNamespace(output=args.out),"STOPPED",error=str(error))
        raise
