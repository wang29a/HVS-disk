"""Replace the r2 G3 deletion arm with B and replay its single-factor ablations."""
import argparse
import json
import os
from pathlib import Path

from prepare_smoke import digest, matrix
from run_delete_pq_round9 import check
from run_followup_gates import progress
from run_laion2m_paper import MAIN, PREP, final_query, policy, run_case, validate_cohort
from run_laion2m_pq_round2 import PMEM, command, status
from run_laion2m_pq_round5 import sample
from run_laion2m_pq_round6 import prepare_image
from run_laion2m_performance import log_rows
from run_smoke import execute, write


MAIN_DELETE = ("G3-delete", "delete", "G3", "", 10)
ABLATIONS = [
    ("delete-all-expand", "delete", "G3", "all-expand", 2),
    ("delete-no-incoming", "delete", "G3", "no-incoming", 2),
    ("delete-no-shortlist", "delete", "G3", "no-shortlist", 2),
    ("delete-entry-reread", "delete", "G3", "entry-reread", 2),
]
EXTRAS = {"all-expand": ["--repair-expand-all-tiers"], "no-incoming": ["--repair-skip-incoming"]}
DELETE_CASES = ["G1-delete", "G2-delete", "G3-delete"]
R2_G3 = ("G3-r2-delete", "delete", "G3-r2", "", 10)


def extra_options(recipe):
    return ["--repair-expand-deleted-only"] + EXTRAS.get(recipe[3], [])


def check_small(args):
    marker = args.output / "small.json"
    if marker.exists():
        return
    source = args.experiment / "delete-gate-aligned"
    expected = json.loads((args.round9 / "small.json").read_text())["B"]["graph_sha256"]
    count = matrix(source/"delete.bin", "<u4").size
    data = {}
    for recipe in [MAIN_DELETE, *ABLATIONS]:
        name, op, group, drop, _ = recipe
        work = args.output / "small" / name
        image, layout = prepare_image(source/"initial", work)
        raw, plan = work/"delete.jsonl", work/"delete.txt"
        plan.write_text(f"1 delete {source/'delete.bin'} -\n", encoding="ascii")
        options = layout + policy(op, group, drop) + extra_options(recipe)
        execute(work/"run.log", PREP+command(args,image,plan,raw,options,10,device=PMEM),os.environ)
        update, audit = log_rows(raw)
        check(update,audit,"B",1,count)
        sha = digest(image/"graph.pages")
        if name == MAIN_DELETE[0] and sha != expected:
            raise RuntimeError("new G3 does not match the round 9 B fixture")
        if drop == "no-incoming":
            base = data[MAIN_DELETE[0]]["update"]
            if (update["incoming_bytes"] or update["repair_nodes"] != base["repair_nodes"]
                    or update["repair_tier_nodes"] != base["repair_tier_nodes"]):
                raise RuntimeError("no-table ablation did not preserve repair planning and tier decisions")
        elif not update["incoming_bytes"]:
            raise RuntimeError("the repair variant was expected to retain the incoming table")
        if drop == "no-shortlist" and update["pq_read_pages"]:
            raise RuntimeError("no-prefilter deletion read PQ pages")
        data[name] = dict(graph_sha256=sha, update=update, audit=audit)
    write(args.output, "small", data)


def link_reference(directory, name, source):
    link = directory / name
    if link.is_symlink():
        if link.resolve() != source.resolve():
            raise RuntimeError(f"reference link changed: {link}")
    else:
        link.symlink_to(source, target_is_directory=source.is_dir())


def verify(args):
    r2 = json.loads((args.r2/"manifest.json").read_text())
    samples = {}
    for batch in range(1,11):
        ids = sample(args.frozen,"delete",batch,0)
        sha = digest(ids)
        if sha != r2["samples"][ids.name]:
            raise RuntimeError(f"r2 deletion trajectory changed: {ids}")
        samples[ids.name] = sha
        case = f"delete-{batch*20000:06d}"
        if validate_cohort(args.inputs/"ground-truth"/case, batch==10) != r2["truth"][case]:
            raise RuntimeError(f"r2 report cohort changed: {case}")
    if validate_cohort(args.inputs/"tune-truth/delete-200000",True) != r2["truth"]["tune-delete-200000"]:
        raise RuntimeError("r2 tuning cohort changed")
    xyz = args.inputs/"shared/xy.pages"
    args.coordinates_hash = digest(xyz)
    if args.coordinates_hash != r2["deletion_coordinates"]:
        raise RuntimeError("r2 coordinates changed")
    refs = {}
    for name, op, *_ in [recipe for recipe in MAIN if recipe[0] != MAIN_DELETE[0]]:
        result = args.r2/(name+"-results.json")
        refs[name] = digest(result)
        link_reference(args.output, result.name, result)
        if op=="delete":
            final = args.r2/("final-"+name)
            if not final.is_dir():
                raise RuntimeError(f"r2 final deletion image missing: {name}")
            link_reference(args.output, final.name, final)
    old = args.r2/"G3-delete-results.json"
    refs[R2_G3[0]] = digest(old)
    link_reference(args.output,R2_G3[0]+"-results.json",old)
    signature = dict(driver=digest(args.driver),script=digest(Path(__file__)),reference=refs,
                     recipe=[[r,extra_options(r)] for r in [MAIN_DELETE,*ABLATIONS]],
                     deletion_samples=samples,coordinates_sha256=args.coordinates_hash,
                     old_r2_manifest=digest(args.r2/"manifest.json"),round9_small=digest(args.round9/"small.json"))
    marker = args.output/"manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != json.loads(json.dumps(signature)):
        raise RuntimeError("round 10 experiment identity changed")
    write(args.output,"manifest",signature)


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    args.frozen=args.inputs/"measurements/pq-update-round5-20261129"
    if not (args.output/"PROGRESS.md").exists():
        progress(args.output,"第十轮执行清单","小图检查 → B 正式删除十批 → 三路末图三轮配对 → 四项两批消融 → 报告。")
    status(args,"VERIFYING_INPUTS")
    verify(args)
    status(args,"VERIFYING_SMALL")
    check_small(args)
    if args.mode=="preflight":
        status(args,"PREFLIGHT_PASSED")
        return
    run_case(args,MAIN_DELETE,extra_options(MAIN_DELETE))
    final_query(args,"delete",DELETE_CASES,"delete-main",ensure_report_bracket=True)
    for recipe in ABLATIONS:
        run_case(args,recipe,extra_options(recipe))
    status(args,"REPORTING")
    from report_delete_pq_round10 import generate
    generate(args.output)
    progress(args.output,"第十轮完成","正式删除、三轮配对和四项消融已归档。")
    status(args,"COMPLETE",report=str(args.output/"LAION2M-DELETE-B-REPORT.md"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("preflight","formal"))
    for field in ("output","r2","round9","inputs","experiment","lock","stage","driver"):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    try:
        run(args)
    except Exception as e:
        status(args,"STOPPED",error=str(e))
        raise
