"""Blocked exhaustive ground truth for all insertion/deletion checkpoints."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from run_smoke import write
from run_steady_quality import state

DB_BLOCK = 32768
Q_BLOCK = 128


def trajectories(root, n, additions, rounds, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    live = np.arange(n,dtype="<u4")
    death = np.full(n,rounds+1,dtype=np.uint8)
    plan = []
    for step in range(1,rounds+1):
        size=len(live)//100
        drawn=np.sort(rng.choice(live,size=size,replace=False))
        death[drawn]=step
        live=live[death[live]>step]
        target=root/f"delete-{step:02d}.bin"
        write_matrix(target,drawn[:,None])
        plan.append(dict(step=step,insertion_points=additions//rounds,deletion_points=size,
                         delete_ids_sha256=digest(target),live_after_deletion=len(live)))
    death.tofile(root/"death-round.u8")
    write(root,"trajectory",dict(seed=seed,batches=plan,death_sha256=digest(root/"death-round.u8")))
    return death


def distances(q, points):
    normq=np.einsum("ij,ij->i",q,q)
    normx=np.einsum("ij,ij->i",points,points)
    values=q@points.T
    values*= -2
    values+=normx
    values+=normq[:,None]
    for i,row in enumerate(values):
        near=np.flatnonzero(row<1e-8)
        delta=points[near]-q[i]
        row[near]=np.einsum("ij,ij->i",delta,delta)
    return np.sqrt(values,out=values)


def top(scores, ids):
    if len(ids)<=10:
        order=np.lexsort((np.broadcast_to(ids,scores.shape),scores),axis=1)
        return np.take_along_axis(scores,order,axis=1),ids[order]
    choice=np.argpartition(scores,(9,10),axis=1)[:,:11]
    edge=np.take_along_axis(scores,choice[:,9:11],axis=1)
    out=choice[:,:10].copy()
    for i in np.flatnonzero(edge[:,0]==edge[:,1]):
        tied=np.flatnonzero(scores[i]<=edge[i,0])
        out[i]=tied[np.lexsort((ids[tied],scores[i,tied]))][:10]
    return np.take_along_axis(scores,out,axis=1),ids[out]


def merge(left,right):
    if left is None:
        return right
    score=np.concatenate((left[0],right[0]),axis=1)
    ids=np.concatenate((left[1],right[1]),axis=1)
    order=np.lexsort((ids,score),axis=1)[:,:10]
    return np.take_along_axis(score,order,axis=1),np.take_along_axis(ids,order,axis=1)


def truth(root, initial, inserts, queries, death, rounds, scope):
    target=root/"truth"
    target.mkdir()
    bases={role:tuple(matrix(p/f"{axis}.bin","<f4") for axis in ("x","y"))
           for role,p in (("initial",initial),("insert",inserts))}
    n=len(bases["initial"][0])
    step=len(bases["insert"][0])//rounds
    cohorts={role:tuple(np.asarray(matrix(path/f"{axis}.bin","<f4"),dtype="f8") for axis in ("x","y"))
             for role,path in queries.items()}
    scores={}
    for role,(qx,qy) in cohorts.items():
        scores[role]=[[None]*(2*rounds+1) for _ in ALPHAS]
    # Buckets 0..rounds-1 are deleted at that step, round n is the
    # survivor bucket, and the remaining buckets are insertion batches.
    for kind,(x,y) in bases.items():
        blocks = ([(lo,min(lo+DB_BLOCK,n)) for lo in range(0,n,DB_BLOCK)] if kind=="initial" else
                   [(lo,min(lo+DB_BLOCK,(i+1)*step)) for i in range(rounds)
                    for lo in range(i*step,(i+1)*step,DB_BLOCK)])
        for part,(lo,hi) in enumerate(blocks):
            if part%4==0:
                state(scope,"COMPUTING_EXACT_GT",scale=root.name,part=kind,scanned_rows=lo,total=len(x))
            dx,dy=(np.ascontiguousarray(axis[lo:hi],dtype="f8") for axis in (x,y))
            ids=np.arange(lo+(n if kind=="insert" else 0),hi+(n if kind=="insert" else 0),dtype="<u4")
            if kind=="initial":
                groups=[(bucket,np.flatnonzero(death[lo:hi]==bucket+1)) for bucket in range(rounds+1)]
                groups=[(bucket,ix) for bucket,ix in groups if len(ix)]
            else:
                groups=[(rounds+1+lo//step,None)]
            for role,(qx,qy) in cohorts.items():
                for start in range(0,len(qx),Q_BLOCK):
                    end=min(start+Q_BLOCK,len(qx))
                    a,b=distances(qx[start:end],dx),distances(qy[start:end],dy)
                    for ai,alpha in enumerate(ALPHAS):
                        weight=float(np.float32(alpha))
                        score=weight*a+(1-weight)*b
                        for bucket,ix in groups:
                            candidate=top(score if ix is None else score[:,ix],ids if ix is None else ids[ix])
                            store=scores[role][ai]
                            if store[bucket] is None:
                                store[bucket]=(np.full((len(qx),10),np.inf),np.full((len(qx),10),2**32-1,dtype="<u4"))
                            old=store[bucket]
                            merged=merge((old[0][start:end],old[1][start:end]),candidate)
                            for dest,source in zip(old,merged):
                                dest[start:end]=source
    hashes={}
    for role,results in scores.items():
        for ai,alpha in enumerate(ALPHAS):
            for kind in ("initial","insert","delete"):
                for checkpoint in (range(1,rounds+1) if kind!="initial" else (0,)):
                    use=range(checkpoint,rounds+1) if kind=="delete" else range(rounds+1+checkpoint)
                    combined=None
                    for bucket in use:
                        combined=merge(combined,results[ai][bucket])
                    matched=combined[1]
                    if (matched==(2**32-1)).any() or any(len(set(row))!=10 for row in matched.tolist()):
                        raise RuntimeError("invalid exhaustive Top-10")
                    dest=target/f"{role}-{kind}-{checkpoint:02d}"
                    dest.mkdir(exist_ok=True)
                    for axis in ("x","y"):
                        link=dest/f"{axis}.bin"
                        if not link.is_symlink():
                            link.symlink_to((queries[role]/link.name).resolve())
                    file=dest/f"gt-{alpha}.bin"
                    write_matrix(file,matched)
                    hashes[str(file.relative_to(root))]=digest(file)
    write(root,"truth-identity",hashes)
