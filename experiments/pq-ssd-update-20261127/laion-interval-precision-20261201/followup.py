"""Evaluate the conditional SSD admission and, when eligible, run the two-batch comparison."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from first_delete_truth import top10
from prepare_smoke import ALPHAS, digest, matrix, write_matrix
from quality import CASES, flags, load, raw, verify
from run_laion2m_paper import publish_snapshot
from run_laion_full_paper import SSD_COORDS, archive, batch_update, check_trace, disk_guard, pair, stage_image
from run_laion2m_paper import output_options
from run_smoke import write


def decision(args):
    matrix = load(args.output / "full-quality.json")
    baseline = matrix["G1"]
    old = matrix["ACAR10"]
    evaluation = {}
    for case, row in matrix.items():
        if case in ("G1", "ACAR10"):
            continue
        bounds = {}
        for alpha, rec in row["queries"].items():
            target = baseline["queries"][alpha]
            bounds[alpha] = rec["pq_pages"] / target["pq_pages"] - 1 if rec["status"] == target["status"] == "ok" else None
        valid = all(v is not None for v in bounds.values())
        max_gap = max(bounds.values()) if valid else None
        ratio = row["interval_us"] / old["interval_us"] - 1
        evaluation[case] = dict(pq_over_g1=bounds, max_pq_over_g1=max_gap, interval_over_acar10=ratio,
                                qualifies=valid and max_gap <= .05 and ratio <= .10)
    eligible = [k for k, r in evaluation.items() if r["qualifies"]]
    winner = min(eligible, key=lambda k: (evaluation[k]["max_pq_over_g1"],
                                          evaluation[k]["interval_over_acar10"])) if eligible else None
    write(args.output, "ssd-gate", dict(selected=winner, evaluated=evaluation,
                                      max_pq_gap=.05, max_interval_growth=.10))
    return winner


def dual_truth(args):
    frozen = args.full / "inputs"
    coords = Path(load(args.output / "inputs.json")["full"]["image"]) / "coordinates.pages"
    n = 10_642_155
    points = np.memmap(coords, mode="r", dtype="<f4", shape=(n, 1024))
    live = np.ones(n, dtype=bool)
    first = matrix(frozen / "delete-01.bin", "<u4").ravel()
    second = matrix(frozen / "delete-02.bin", "<u4").ravel()
    live[first] = live[second] = False
    only_second = np.ones(n, dtype=bool)
    only_second[second] = False
    kept = np.flatnonzero(live).astype("<u4")
    if len(kept) != n - first.size - second.size:
        raise ValueError("frozen two-batch live set is invalid")
    stamp = load(frozen / "truth-identity.json")["files"]
    for label, source in (("report", args.diagnosis / "first-delete-truth"),
                          ("tune", frozen / "insert-tune-05")):
        dst = args.output / ("delete2-" + label)
        dst.mkdir(exist_ok=True)
        for name in ("x.bin", "y.bin"):
            shutil.copyfile(source / name, dst / name)
        qx, qy = (matrix(source / (key + ".bin"), "<f4").astype("f8") for key in ("x", "y"))
        proof = {}
        for a in ALPHAS:
            name = "gt-{}.bin".format(a)
            old = source / name
            expected = load(source / "truth.json")[str(a)]["sha256"] if label == "report" else stamp["insert-tune-05/" + name]
            verify(old, expected)
            if label == "report" and a == .5:
                previous = verify(frozen / "delete-report-02" / name, stamp["delete-report-02/" + name])
                shutil.copyfile(previous, dst / name)
                affected = 0
            else:
                result = matrix(old, "<u4").copy()
                must_check = only_second if label == "report" else live
                impacted = np.flatnonzero(np.any(~must_check[result], axis=1))
                if len(impacted):
                    result[impacted] = top10(points[:, :512], points[:, 512:], kept, qx[impacted], qy[impacted], a)
                if np.any(~live[result]):
                    raise ValueError("second checkpoint truth contains a deleted node")
                write_matrix(dst / name, result)
                affected = len(impacted)
            proof[str(a)] = dict(sha256=digest(dst / name), recomputed_queries=affected)
            print(label, a, proof[str(a)], flush=True)
        write(dst, "proof", proof)
    write(args.output, "two-batch-truth", dict(state="READY", live=len(kept)))


def ssd(args):
    winner = load(args.output / "ssd-gate.json")["selected"]
    if winner is None:
        return
    if load(args.output / "two-batch-truth.json")["state"] != "READY":
        raise ValueError("two-batch exact truth is not ready")
    if load(args.output / "compatibility-gate.json")["driver"] != digest(args.driver):
        raise ValueError("timing driver differs from gate")
    source = load(args.output / "inputs.json")["full"]
    frozen = args.full / "inputs"
    initial = Path(source["image"])
    args.stage.mkdir()
    disk_guard(args)
    expected = load(args.full / "STAGE1-MANIFEST.json")["artifacts"]["shared/xy.pages"]["sha256"]
    verify(SSD_COORDS, expected)
    data, images = {}, {}
    for case in ("G1", "ACAR10", winner):
        name = case + "-delete"
        img = stage_image(args, name, initial, SSD_COORDS, source["points"], True)
        images[name] = img
        updates, audits, gone = [], [], np.empty(0, dtype="<u4")
        options = flags(img, case, source["points"])
        for b in (1, 2):
            disk_guard(args)
            d = "delete-{:02d}.bin".format(b)
            ids = verify(frozen / d, load(frozen / "trajectory.json")["sha256"][d])
            side = args.stage / "{}-{}-side".format(name, b)
            side.mkdir()
            stem = "{}-{:02d}".format(name, b)
            plan = args.output / (stem + ".plan")
            plan.write_text("{} delete {} -\n".format(b, ids))
            result = batch_update(args, img, plan, stem, "delete", options + output_options(img, side, False),
                                  0 if case == "G1" else 10, side, False)
            update, audit = raw(result)
            if update["coordinates_write_pages"] or update["points"] != matrix(ids, "<u4").size:
                raise ValueError("unexpected deletion I/O or trajectory")
            publish_snapshot(result, img, side)
            side.rmdir()
            gone = np.concatenate((gone, matrix(ids, "<u4").ravel()))
            check_trace(img, "delete", source["points"], gone)
            updates.append(update)
            audits.append(audit)
        archive(args, img, name)
        data[name] = dict(updates=updates, audits=audits)
        write(args.output, "conditional-updates", data)
    results = pair(args, "delete", images, args.output / "delete2-tune", args.output / "delete2-report")
    verify(SSD_COORDS, expected)
    for path in images.values():
        shutil.rmtree(str(path))
    args.stage.rmdir()
    write(args.output, "conditional-result", dict(gate=winner, updates=data, results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("output", "full", "diagnosis", "stage", "driver"):
        p.add_argument(name, type=Path)
    p.add_argument("mode", choices=("decision", "truth", "ssd"))
    args = p.parse_args()
    if args.mode == "decision":
        decision(args)
    elif args.mode == "truth":
        if load(args.output / "ssd-gate.json")["selected"]:
            dual_truth(args)
    else:
        ssd(args)
