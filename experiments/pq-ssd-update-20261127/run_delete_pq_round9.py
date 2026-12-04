"""Measure CA-PFR expansion variants against r2 deletion at identical checkpoints."""
import argparse
import json
import os
from pathlib import Path
import shutil
import uuid

import numpy as np

from prepare_laion2m import N
from prepare_smoke import digest, matrix, write_matrix
from run_followup_gates import progress
from run_laion2m_paper import PREP, guarded_update, measured, output_options, policy, publish_snapshot
from run_laion2m_pq_round2 import PMEM, command, stage_bytes, status
from run_laion2m_pq_round3 import settle_update
from run_laion2m_pq_round4 import staging
from run_laion2m_pq_round5 import query_line, sample, staged_input, state_flags
from run_laion2m_pq_round6 import prepare_image
from run_laion2m_performance import log_rows
from run_smoke import execute, write


VARIANTS = {
    "G1": [],
    "G3": [],
    "A": ["--repair-expand-limit", 80],
    "B": ["--repair-expand-deleted-only"],
    "C": ["--repair-expand-limit", 80, "--repair-expand-deleted-only"],
}
SHORT = 2000
FULL = 20_000
ALPHA = 0.5
DEPTH = 100


def options(name):
    return policy("delete", "G1" if name == "G1" else "G3", "") + VARIANTS[name]


def angle(name):
    return 0 if name == "G1" else 10


def small(args):
    saved = args.output / "small.json"
    if saved.exists():
        return
    source = args.experiment / "delete-gate-aligned"
    previous = json.loads((args.r2 / "preflight/small.json").read_text())
    data = {}
    for name in VARIANTS:
        work = args.output / "small" / name
        image, layout = prepare_image(source / "initial", work)
        raw, plan = work / "delete.jsonl", work / "delete.txt"
        plan.write_text(f"1 delete {source / 'delete.bin'} -\n", encoding="ascii")
        execute(work / "run.log", PREP + command(args, image, plan, raw, layout+options(name),
                                               angle(name), device=PMEM), os.environ)
        update, audit = log_rows(raw)
        check(update, audit, name, 1, matrix(source/"delete.bin", "<u4").size)
        sha = digest(image/"graph.pages")
        if name in ("G1", "G3") and sha != previous[name+"-delete"]["graph_sha256"]:
            raise RuntimeError(f"{name} small replay differs from frozen r2")
        data[name] = dict(graph_sha256=sha, update=update, audit=audit)
    write(args.output, "small", data)


def exact_scores(points, x, y):
    points = np.asarray(points, dtype="<f8")
    distances = []
    for candidates, query in ((points[:, :512], x), (points[:, 512:], y)):
        q = np.asarray(query, dtype="<f8")
        squared = np.einsum("ij,ij->i", candidates, candidates) + q@q - 2*(candidates@q)
        distances.append(np.sqrt(np.maximum(0., squared)))
    return ALPHA*distances[0] + (1-ALPHA)*distances[1]


def prefix_truth(args, points=SHORT):
    if not 0 < points < FULL:
        raise ValueError("expected a strict prefix of the first frozen deletion batch")
    root = args.output / f"delete-{points:06d}"
    root.mkdir(exist_ok=True)
    cohort = args.inputs / "ground-truth/delete-020000"
    r2 = json.loads((args.r2 / "manifest.json").read_text())
    frozen_sample = sample(args.frozen, "delete", 1, 0)
    if digest(frozen_sample) != r2["samples"][frozen_sample.name]:
        raise RuntimeError("first frozen r2 deletion batch changed")
    deleted = matrix(frozen_sample, "<u4").ravel()
    if len(deleted) != FULL or len(np.unique(deleted)) != FULL:
        raise RuntimeError("missing or duplicate IDs in the deletion batch")
    for name in ("x.bin", "y.bin", "gt-0.5.bin"):
        if digest(cohort/name) != r2["truth"]["delete-020000"][name]:
            raise RuntimeError("r2 cohort identity differs")
    coords_path = args.inputs / "shared/xy.pages"
    if digest(coords_path) != r2["deletion_coordinates"]:
        raise RuntimeError("r2 coordinates differ")
    coords = np.memmap(coords_path, mode="r", dtype="<f4", shape=(N,1024))
    qx, qy = (matrix(cohort/(axis+".bin"), "<f4") for axis in ("x", "y"))
    existing = matrix(cohort/"gt-0.5.bin", "<u4")
    if existing.shape != (len(qx), 10) or len(qx) != len(qy) or np.isin(existing, deleted).any():
        raise RuntimeError("unexpected truth for the 20,000-ID checkpoint")

    # A shorter deletion adds back the suffix of the original batch.
    # The existing top 10 and the restored points suffice for exact top 10.
    restored = deleted[points:]
    vectors = np.asarray(coords[restored], dtype="<f8")
    result = np.empty_like(existing)
    for i, (x, y, top) in enumerate(zip(qx, qy, existing)):
        ids = np.concatenate((top, restored))
        scores = np.concatenate((exact_scores(coords[top], x, y), exact_scores(vectors, x, y)))
        result[i] = ids[np.lexsort((ids, scores))[:10]]
    for axis in ("x", "y"):
        shutil.copyfile(cohort/(axis+".bin"), root/(axis+".bin"))
    write_matrix(root/"gt-0.5.bin", result)
    prefix = args.output/"delete-prefix.bin"
    write_matrix(prefix, deleted[:points].reshape(-1,1))
    write(args.output, "prefix-identity", dict(prefix=digest(prefix), cohort={p.name:digest(p) for p in root.iterdir()}))
    return prefix, root


def check(update, audit, name, batch, points):
    if (update["phase"] != "delete" or audit["phase"] != "audit" or update["batch"] != batch
            or update["points"] != points or update["merge_threads"] != 8 or update["pq_page_bytes"] != 4096
            or update["shared_cache_bytes"] or not update["uniform_update_simd"]
            or "unreachable_live" not in audit):
        raise RuntimeError(f"wrong deletion replay configuration for {name}, batch {batch}")
    if sum(update["repair_tier_nodes"]) != update["repair_nodes"]:
        raise RuntimeError("repair tier counts differ")
    if "--repair-expand-limit" in VARIANTS[name]:
        if update["prefilter_pairs"] > 80*update["prefilter_rows"]:
            raise RuntimeError("prefilter input exceeded the expansion cap")
    if name in ("B", "C") and any(t["steps"][1]["requests"][0] for t in update["repair_tiers"]):
        raise RuntimeError("shared deleted rows unexpectedly performed per-node expansion topology reads")


def replay(args, name, batches, prefix=None, cohort=None):
    label = (f"screen-{name}" if prefix else f"confirm-{name}")
    done = args.output/(label+"-results.json")
    if done.is_file():
        return json.loads(done.read_text())
    attempt = f"{label}-a{uuid.uuid4().hex[:12]}"
    result = dict(updates=[], audits=[], queries=[])
    manifest = json.loads((args.r2/"manifest.json").read_text())
    status(args, "STAGING_DELETE", case=label)
    with staging(args, "delete-pq-round9-"+attempt, stage_bytes(args, N)+512*2**20) as image:
        staged_input(args, image, "delete", args.frozen/"delete-dense", args.frozen)
        settle_update(args, image, label)
        removed = []
        for batch in range(1,batches+1):
            stem = f"{attempt}-{batch:02d}"
            ids = prefix or sample(args.frozen, "delete", batch, 0)
            if not prefix and digest(ids) != manifest["samples"][ids.name]:
                raise RuntimeError("confirmation deletion trace identity changed")
            removed.extend(matrix(ids,"<u4").ravel())
            work_plan = args.output/(stem+".txt")
            side = image/"next-state"
            side.mkdir()
            work_plan.write_text(f"{batch} delete {ids} -\n",encoding="ascii")
            raw = guarded_update(args, image, work_plan, stem,
                                 options(name)+["--max-points",N]+output_options(image, side, False),
                                 angle(name), "delete", side)
            update, audit = log_rows(raw)
            check(update,audit,name,batch,SHORT if prefix else FULL)
            publish_snapshot(raw,image,side)
            side.rmdir()
            dead = np.fromfile(image/"deleted.u32", dtype="<u4")
            if int(dead[0]) != len(removed) or not np.array_equal(dead[1:],np.sort(removed)):
                raise RuntimeError("persisted deleted IDs differ")
            q = cohort or args.inputs/"ground-truth"/f"delete-{batch*FULL:06d}"
            if not cohort and any(digest(q/f) != manifest["truth"][q.name][f]
                                  for f in ("x.bin", "y.bin", "gt-0.5.bin")):
                raise RuntimeError("confirmation query truth identity changed")
            query_plan = args.output/(stem+"-query.txt")
            query_plan.write_text(query_line(batch,q,DEPTH,ALPHA),encoding="ascii")
            raw = measured(args,image,query_plan,"check-"+stem,state_flags(image)+["--query-threads",8],0)
            query, = log_rows(raw)
            if query["phase"]!="query" or query["L"]!=DEPTH or query["alpha"]!=ALPHA:
                raise RuntimeError("unexpected fixed query settings")
            for kind,row in (("updates",update),("audits",audit),("queries",query)):
                result[kind].append(row)
            write(args.output,label+"-progress",result)
        result["final_graph_sha256"] = digest(image/"graph.pages")
    write(args.output,label+"-results",result)
    progress(args.output,label,f"Accepted {batches} batches.")
    return result


def throughput(d, count=None):
    rows = d["updates"][:count]
    return sum(r["points"] for r in rows)/sum(r["seconds"] for r in rows)


def quality(test, reference):
    checks = []
    for audit, base, query, truth in zip(test["audits"],reference["audits"],test["queries"],reference["queries"]):
        checks.append(dict(
            zero=10*audit["new_zero_indegree"] <= 11*base["new_zero_indegree"],
            unreachable=10*audit["unreachable_live"] <= 11*base["unreachable_live"],
            recall=abs(query["recall"]-truth["recall"]) <= .002+1e-12))
    return dict(pass_quality=all(all(row.values()) for row in checks), checks=checks)


def summarize(d):
    u = d["updates"]
    tiers = []
    for i in range(3):
        n = sum(v["repair_tier_nodes"][i] for v in u)
        steps = [step for v in u for step in v["repair_tiers"][i]["steps"]]
        pages = [sum(step["requests"][f] for step in steps)/n if n else None for f in (1,2,0)]
        tiers.append(dict(nodes=n,pages_per_node=pages))
    return dict(throughput=throughput(d),tiers=tiers,
                device_reads=sum(v["device_reads"] for v in u),
                audit=[dict(zero=v["new_zero_indegree"],unreachable=v["unreachable_live"]) for v in d["audits"]],
                recall=[q["recall"] for q in d["queries"]])


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    args.frozen=args.inputs/"measurements/pq-update-round5-20261129"
    if args.mode == "prepare":
        status(args,"VALIDATING_SMALL")
        small(args)
        prefix_truth(args)
        status(args,"READY")
        return
    if not (args.output/"small.json").is_file():
        raise RuntimeError("small validation is required before screening")
    qc = args.output/"alpha09/results.json"
    if not qc.is_file():
        raise RuntimeError("paired alpha=0.9 follow-up is unfinished")
    prefix, cohort = args.output/"delete-prefix.bin", args.output/"delete-002000"
    identity=json.loads((args.output/"prefix-identity.json").read_text())
    if digest(prefix)!=identity["prefix"] or any(digest(cohort/n)!=v for n,v in identity["cohort"].items()):
        raise RuntimeError("frozen prefix or query truth changed")
    screen = {name:replay(args,name,1,prefix,cohort) for name in VARIANTS}
    checks = {name:dict(quality(d, screen["G3"]), faster_than_G1=throughput(d)>throughput(screen["G1"]))
              for name,d in screen.items() if name in ("A","B","C")}
    results=dict(screen={k:summarize(v) for k,v in screen.items()},checks=checks,confirm={})
    write(args.output,"screen",results)
    references = {name:json.loads((args.r2/(name+"-delete-results.json")).read_text()) for name in ("G1","G3")}
    for name,q in checks.items():
        if q["pass_quality"] and q["faster_than_G1"]:
            d=replay(args,name,2)
            results["confirm"][name]=dict(summarize(d),check=quality(d,references["G3"]),
                                           faster_than_G1=throughput(d)>throughput(references["G1"],2),
                                           r2_g1_throughput=throughput(references["G1"],2))
    write(args.output,"results",results)
    status(args,"COMPLETE")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","measure"))
    for field in ("output","r2","inputs","experiment","lock","stage","driver"):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    try:
        run(args)
    except Exception as e:
        status(args,"STOPPED",error=str(e))
        raise
