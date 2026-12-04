"""Replay the missing alpha=0.9 deletion cell against the frozen r2 final graphs."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import statistics
import time

from run_laion2m_paper import measured, query_projection, stage_query_images
from run_laion2m_pq_round2 import GRID, bracket, status
from run_laion2m_pq_round4 import staging
from run_laion2m_pq_round5 import query_line, state_flags
from run_laion2m_performance import log_rows
from run_smoke import write


CASES = ("G1-delete", "G2-delete", "G3-delete")
ALPHA = 0.9


def interpolate(rows):
    bounds = bracket(rows)
    result = dict(max_L=rows[-1]["L"], max_recall=rows[-1]["recall"])
    for row in rows:
        if abs(row["alpha"] - ALPHA) > 1e-7:
            raise RuntimeError("unexpected query weight in supplement")
    if bounds is None:
        return dict(result, reached_95=False)
    lo, hi, w = bounds
    return dict(result, reached_95=True, L=[lo["L"], hi["L"]],
                mean_ms=(lo["mean_us"]*(1-w)+hi["mean_us"]*w)/1000,
                pq_pages=lo["pq_read_pages"]/lo["queries"]*(1-w)+hi["pq_read_pages"]/hi["queries"]*w)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "results.json").exists():
        return
    previous = SimpleNamespace(output=args.r2)
    grids = json.loads((args.r2 / "delete-main-query-grid.json").read_text())
    depths = {case: grids[case][str(ALPHA)] for case in CASES}
    depths[CASES[0]] = [L for L in (*GRID, 3072, 4096) if L >= max(depths[CASES[0]])]
    plans = {case: args.output / (case + ".txt") for case in CASES}
    for case, plan in plans.items():
        plan.write_text("".join(query_line(0, args.cohort, L, ALPHA) for L in depths[case]), encoding="ascii")
    results = {case: [] for case in CASES}
    with staging(args, "delete-pq-round9-alpha09", query_projection(previous, CASES)) as parent:
        status(args, "STAGING_STATIC", case="alpha09")
        stage_query_images(previous, CASES, parent)
        status(args, "SETTLING_STATIC", case="alpha09", seconds=600)
        time.sleep(600)
        for i in range(3):
            for case in CASES[i:] + CASES[:i]:
                image = parent / case
                raw = measured(args, image, plans[case], f"static-alpha09-{case}-r{i+1}",
                               state_flags(image)+["--query-threads", 8], 0, 10)
                rows = log_rows(raw)
                if [x["L"] for x in rows] != depths[case]:
                    raise RuntimeError("supplement returned an unexpected query grid")
                results[case].append(interpolate(rows))
                write(args.output, "progress", results)
    summary = {}
    for case, rows in results.items():
        accepted = [r for r in rows if r["reached_95"]]
        summary[case] = dict(rounds=len(accepted), max_depth=depths[case][-1])
        if len(accepted) == 3:
            means = [r["mean_ms"] for r in accepted]
            summary[case].update(mean_ms=statistics.median(means), min_ms=min(means), max_ms=max(means),
                                 pq_pages=statistics.median(r["pq_pages"] for r in accepted))
    write(args.output, "results", dict(rounds=results, summary=summary))
    status(args, "COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("output", "r2", "cohort", "lock", "stage", "driver"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as e:
        status(args, "STOPPED", error=str(e))
        raise
