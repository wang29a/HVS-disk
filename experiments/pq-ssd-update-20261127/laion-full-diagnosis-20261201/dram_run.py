"""Run read-only archive queries and the four first-batch DRAM variants."""

import argparse
import csv
import json
import os
from pathlib import Path

from delete_summary import digest
from prepare_smoke import ALPHAS, matrix
from run_laion2m_paper import policy
from run_laion2m_pq_round2 import bracket, command
from run_laion_full_paper import storage_flags
from run_smoke import execute, write


CASES = ("G1", "G3-final", "G3-lite", "G3-all-expand")


def diagnostic_state(args, state, **fields):
    write(args.output, "dram-status", dict(state=state, **fields))


def checkpoint_image(args, directory, original):
    image = args.output / ("image-" + directory)
    image.mkdir(exist_ok=True)
    for p in original.iterdir():
        if p.name in ("graph.pages", "index.meta", "pq.pages", "positions.u32", "center.sum", "centers.bin",
                      "tags.u64", "deleted.u32", "emb_pq_pivots.bin", "loc_pq_pivots.bin"):
            if not (image / p.name).is_symlink():
                (image / p.name).symlink_to(p)
    if not (image / "coordinates.pages").is_symlink():
        (image / "coordinates.pages").symlink_to(args.coordinates)
    return image


def query_stats(query):
    codes = query["per_query_pq_codes"]
    expanded = query["per_query_expanded"]
    return dict(alpha=query["alpha"], L=query["L"], recall=query["recall"], n=query["queries"],
                pq_pages_per_query=query["pq_read_pages"] / query["queries"],
                expanded_per_query=sum(expanded) / len(expanded), pq_codes_per_query=sum(codes) / len(codes),
                codes_per_expansion=sum(codes) / sum(expanded), result_hash=query["result_hash"])


def quality_at_95(sweep):
    sweeps = []
    for alpha in ALPHAS:
        rows = sorted([r for r in sweep if r["alpha"] == alpha], key=lambda r: r["L"])
        match = bracket(rows)
        if match is None:
            first, last = rows[0], rows[-1]
            if first["recall"] >= .95 and first["L"] == first["minimum_legal_depth"]:
                low, high, fraction = first, first, 0
                state = "minimum legal depth"
            else:
                sweeps.append(dict(alpha=alpha, status="not bracketed", last_L=last["L"],
                                   last_recall=last["recall"]))
                continue
        else:
            low, high, fraction = match
            state = "bracketed"
        lo, hi = query_stats(low), query_stats(high)
        row = {name: lo[name] * (1 - fraction) + hi[name] * fraction
               for name in ("L", "pq_pages_per_query", "expanded_per_query", "pq_codes_per_query",
                            "codes_per_expansion")}
        sweeps.append(dict(alpha=alpha, status=state, L_lo=lo["L"], L_hi=hi["L"],
                           recall_lo=lo["recall"], recall_hi=hi["recall"], **row))
    return sweeps


def replay(args, label, image, jobs, flags, angle):
    plan = args.output / (label + ".plan")
    raw = args.output / (label + ".jsonl")
    plan.write_text(jobs, encoding="ascii")
    opts = storage_flags(image, "delete") + ["--dram", "--query-threads", 8] + flags
    execute(args.output / (label + ".log"), command(args, image, plan, raw, opts, angle, device="-"), os.environ)
    return [json.loads(line) for line in raw.read_text().splitlines()]


def archive_queries(args):
    cohort = args.campaign / "inputs/delete-report-05"
    result = {}
    csv_path = args.output / "fixed-L100-per-query.csv"
    with csv_path.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "alpha", "query_index", "expanded", "pq_codes", "pq_codes_per_expansion"))
        for name in ("G1-delete", "G3-final-delete"):
            diagnostic_state(args, "FIXED_L100", case=name)
            image = checkpoint_image(args, name, args.campaign / "final" / name)
            jobs = "".join("5 query {} 100 {}\n".format(cohort, a) for a in reversed(ALPHAS))
            rows = replay(args, "archive-" + name, image, jobs, [], 0)
            result[name] = [query_stats(r) for r in rows]
            for row in rows:
                for i, (expanded, codes) in enumerate(zip(row["per_query_expanded"], row["per_query_pq_codes"])):
                    writer.writerow((name, row["alpha"], i, expanded, codes, codes / expanded))
    write(args.output, "fixed-L100", result)


def first_batch(args):
    first = args.campaign / "inputs/delete-01.bin"
    affected = matrix(first, "<u4").shape[0]
    allocated = 10_642_155
    image = checkpoint_image(args, "initial", args.campaign / "inputs/full")
    for name in CASES:
        path = args.output / (name + "-result.json")
        if path.is_file():
            continue
        diagnostic_state(args, "FIRST_BATCH_DRAM", case=name)
        group = "G1" if name == "G1" else "G3"
        flags = policy("delete", group, "no-shortlist") + ["--steady-quality"]
        if group == "G3":
            flags += ["--repair-expand-deleted-only"]
            if name == "G3-lite":
                flags += ["--repair-skip-incoming"]
            elif name == "G3-all-expand":
                flags += ["--repair-expand-all-tiers"]
        jobs = "1 delete {} -\n1 audit {} -\n".format(first, allocated - affected)
        jobs += "".join("1 query95 {} {}\n".format(args.truth, a) for a in reversed(ALPHAS))
        rows = replay(args, "first-" + name, image, jobs, flags, 0 if group == "G1" else 10)
        by_phase = {r["phase"]: r for r in rows if r["phase"] != "query"}
        update = by_phase["delete"]
        tiers = update["repair_tiers"]
        for n, profile in zip(update["repair_tier_nodes"], tiers):
            if sum(profile["output_degree"]) != n:
                raise ValueError("repair output-degree histogram does not match the tier count")
        if update["points"] != affected or update["pq_read_pages"] != 0:
            raise ValueError("DRAM diagnostics changed the deletion configuration")
        audit = by_phase["quality_audit"]
        if audit["live"] != allocated - affected:
            raise ValueError("DRAM variant changed the frozen live set")
        write(args.output, name + "-result", dict(update=update, audit=audit, zero=by_phase["zero_delta"],
              query95=quality_at_95([r for r in rows if r["phase"] == "query"])))


def run(args):
    manifest = json.loads((args.campaign / "STAGE1-MANIFEST.json").read_text())["artifacts"]
    if digest(args.coordinates) != manifest["shared/xy.pages"]["sha256"]:
        raise ValueError("DRAM coordinate identity changed")
    if args.mode in ("fixed", "all") and not (args.output / "fixed-L100.json").is_file():
        archive_queries(args)
    if args.mode in ("batch", "all"):
        first_batch(args)
        diagnostic_state(args, "DRAM_COMPLETE")
    else:
        diagnostic_state(args, "FIXED_COMPLETE")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("output", "campaign", "coordinates", "driver", "truth"):
        p.add_argument(name, type=Path)
    p.add_argument("mode", choices=("fixed", "batch", "all"))
    args = p.parse_args()
    try:
        run(args)
    except Exception as exc:
        diagnostic_state(args, "STOPPED", reason=str(exc))
        raise
