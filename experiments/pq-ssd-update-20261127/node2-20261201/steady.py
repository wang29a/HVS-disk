"""Replay the frozen Laion B graph on node2 with duplicate-free insertions."""
import argparse
from collections import deque
from datetime import datetime
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import prepare_full_steady as prep
import run_full_steady as full
import run_steady_quality as steady
from prepare_smoke import digest, matrix, write_matrix
from run_smoke import write

CPUSET = "0,2,4,6,8,10,12,14"
BASE, BATCH, UNIVERSE, ROUNDS = prep.BASE, prep.BATCH, prep.UNIVERSE, prep.ROUNDS
CAPACITY = BASE + BATCH * ROUNDS


def freeze(root, coords, hash_groups):
    groups, distinct = hash_groups(coords)
    if len(groups) != UNIVERSE:
        raise RuntimeError("unexpected canonical vector count")
    prep.save_ids(root / "ln-duplicate-group.bin", groups)
    source = np.empty(CAPACITY, dtype="<u4")
    source[:BASE] = np.arange(BASE, dtype="<u4")
    live = np.arange(BASE, dtype="<u4")
    death = np.full(CAPACITY, ROUNDS + 1, dtype="<u2")
    occupancy = np.bincount(groups[:BASE], minlength=UNIVERSE)
    fifo = deque(range(BASE, UNIVERSE))
    rng = np.random.RandomState(prep.DELETION_SEED)
    checkpoints = {0: live}
    stats = []
    for step in range(1, ROUNDS + 1):
        low = BASE + (step - 1) * BATCH
        inserted = 0
        skipped = 0
        for _ in range(len(fifo)):
            row = fifo.popleft()
            group = groups[row]
            if occupancy[group]:
                fifo.append(row)
                skipped += 1
                continue
            occupancy[group] += 1
            source[low + inserted] = row
            inserted += 1
            if inserted == BATCH:
                break
        if inserted != BATCH:
            raise RuntimeError(f"only {inserted} distinct live-safe insertions in round {step}")
        live = np.concatenate((live, np.arange(low, low + BATCH, dtype="<u4")))
        sample = rng.choice(len(live), BATCH, replace=False)
        victims = live[sample]
        fifo.extend(source[victims].tolist())
        death[victims] = step
        np.subtract.at(occupancy, groups[source[victims]], 1)
        take = np.ones(len(live), dtype=bool)
        take[sample] = False
        live = live[take]
        if len(live) != BASE or occupancy.min() < 0 or occupancy.sum() != BASE:
            raise RuntimeError(f"invalid occupancy in round {step}")
        prep.save_ids(root / f"delete-{step:02d}.bin", victims)
        if step % 5 == 0:
            rows = source[live]
            if np.bincount(rows, minlength=UNIVERSE).max() != 1:
                raise RuntimeError(f"coexisting original row in round {step}")
            checkpoints[step] = live
        stats.append(dict(round=step, inserted=inserted, duplicate_skips=skipped,
                          initial_duplicate_excess=int(BASE - np.count_nonzero(occupancy)),
                          recycled=int(np.count_nonzero(source[low:low+BATCH] < BASE))))
        print(f"trajectory round {step}: {inserted} inserted, {skipped} candidates skipped", flush=True)
    prep.save_ids(root / "tag-to-ln-row.bin", source)
    write_matrix(root / "death-round.bin", death.reshape(-1, 1))
    prep.save_ids(root / "final-live-tags.bin", live)
    initial_live = int(np.count_nonzero(live < BASE))
    absent = BASE - int(np.count_nonzero(source[live] < BASE))
    write(root, "trajectory", dict(
        initial=BASE, universe=UNIVERSE, capacity=CAPACITY, batch=BATCH, rounds=ROUNDS,
        deletion_seed=prep.DELETION_SEED, distinct_vector_pairs=distinct,
        convention="float32 pairs, signed zeros equivalent; every hash match confirmed by vector equality",
        recycling="use fresh tail, then deleted original rows in FIFO order; postpone live duplicates to the tail",
        initial_points_still_live=initial_live, initial_source_rows_absent=absent,
        initial_source_rows_recycled_live=BASE-absent-initial_live, per_round=stats,
        sha256={path.name: digest(path) for path in sorted(root.glob("*.bin"))}))
    return source, checkpoints


def stage(args, preflight, shared, hash_groups):
    root = args.ram
    root.mkdir(exist_ok=True)
    canonical_sha = prep.load(shared / "coordinate-identity.json")["coordinates_sha256"]
    coordinate_path = prep.verify(shared / "xy.pages", canonical_sha)
    coords = np.memmap(coordinate_path, mode="r", dtype="<f4", shape=(UNIVERSE, 1024))
    trace_path = root / "trajectory.json"
    if trace_path.exists():
        trace = prep.load(trace_path)
        for name, expected in trace["sha256"].items():
            prep.verify(root / name, expected)
        source = matrix(root / "tag-to-ln-row.bin", "<u4").ravel()
        death = matrix(root / "death-round.bin", "<u2").ravel()
        checkpoints = {
            step: np.flatnonzero(death[:BASE+step*BATCH] > step).astype("<u4")
            for step in range(0, ROUNDS+1, 5)
        }
    else:
        steady.state(args, "FREEZING_DEDUPLICATED_TRAJECTORY")
        source, checkpoints = freeze(root, coords, hash_groups)

    initial = root / "initial"
    initial.mkdir(exist_ok=True)
    for link in (preflight / "frozen-view/inputs/initial").iterdir():
        target = initial / link.name
        if not target.is_symlink():
            target.symlink_to(link.resolve(strict=True))
        elif target.resolve(strict=True) != link.resolve(strict=True):
            raise RuntimeError(f"wrong initial input: {target}")

    ready = root / "input-identity.json"
    if ready.exists():
        return
    steady.state(args, "STAGING_INSERT_VECTORS")
    for step in range(1, ROUNDS + 1):
        tags = source[BASE+(step-1)*BATCH:BASE+step*BATCH]
        block = coords[tags]
        for name, section in (("x", slice(0, 512)), ("y", slice(512, 1024))):
            out = root / f"{name}-{step:02d}.bin"
            tmp = out.with_suffix(".tmp")
            write_matrix(tmp, block[:, section])
            tmp.replace(out)
    steady.state(args, "EXACT_TRUTH")
    prep.exact_truth(root, shared, coords, source, checkpoints)
    prior = prep.load(preflight / "frozen-view/inputs/input-identity.json")
    proof = {str(path.relative_to(root)): digest(path) for path in sorted(root.glob("queries/*/*.bin"))}
    proof.update({path.name: digest(path) for path in sorted(root.glob("[xy]-*.bin"))})
    write(root, "input-identity", dict(truth_and_inserts=proof, canonical_coordinates=canonical_sha,
          initial_coordinates=prior["initial_coordinates"], initial_graph=prior["initial_graph"]))


def main(root, stage_only):
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "zero-incoming-20261201"))
    from analyze import hash_groups

    preflight = root.parent / "node2-preflight-20261201"
    archive = Path.home() / "node3-pmem-backup-20261201/data"
    args = SimpleNamespace(output=root / "results", ram=root / "inputs",
                           work=root / "work", driver=root / "diagnostic-driver",
                           small=archive / "pmem2/wz-pq-ssd-update-steady-20261201/restart-r2")
    args.output.mkdir(exist_ok=True)
    proof = prep.load(root / "gate/parity.json")
    if not proof["passed"] or proof["node2_driver"] != digest(args.driver):
        raise RuntimeError("node2 native parity gate missing or driver identity changed")
    full.FROZEN = archive / "pmem2/wz-laion-full-20261119"
    full.CAMPAIGN = archive / "pmem2/wz-pq-update-laion-full-20261201"
    steady.BIND[:] = ["numactl", f"--physcpubind={CPUSET}", "--membind=0"]
    try:
        stage(args, preflight, full.FROZEN / "shared", hash_groups)
        steady.state(args, "INPUTS_READY")
        if stage_only:
            return
        initial = args.ram / "initial"
        frozen = prep.load(args.ram / "input-identity.json")
        trace = prep.load(args.ram / "trajectory.json")
        for name, expected in dict(frozen["truth_and_inserts"], **trace["sha256"]).items():
            prep.verify(args.ram / name, expected)
        initial_id = prep.load(full.CAMPAIGN / "inputs/initial/identity.json")
        for name, expected in initial_id["hashes"].items():
            if name != "pack.log":
                prep.verify(initial / name, expected)
        prep.verify(initial / "coordinates.pages", frozen["initial_coordinates"])
        builder = prep.verify(full.FROZEN / "bin/build-B",
            prep.load(full.FROZEN / "protocol/builder-identity.json")["binaries"]["B"]["binary"])
        packer = full.CAMPAIGN / "pack-full-merge2"
        write(args.output, "manifest", dict(trajectory=digest(args.ram / "trajectory.json"),
              input_identity=digest(args.ram / "input-identity.json"), initial_graph=frozen["initial_graph"],
              executable=proof["node2_driver"], builder=digest(builder), packer=digest(packer),
              cpu_binding=CPUSET, numa_memory_node=0, capacity=CAPACITY))
        args.work.mkdir(exist_ok=True)
        snapshot = args.work / "g3-final-pq"
        data = {}
        for method in steady.METHODS:
            complete = args.work / (method + "-complete.json")
            if complete.is_file():
                data[method] = steady.rows(args.output / (method + ".jsonl"))
            else:
                steady.state(args, "RUNNING", method=method, rounds=ROUNDS)
                data[method] = steady.run_driver(args, method, initial, full.build_plan(args, method), CAPACITY,
                                               export=snapshot if method == "G3-final" else None)
            full.check_replay(data[method], method)
            write(args.work, method + "-complete", dict(log=digest(args.output / (method + ".jsonl"))))
            steady.state(args, "METHOD_COMPLETE", method=method)
        data["Rebuilt"] = full.rebuild(args, initial, snapshot, builder, packer)
        full.check_replay(data["Rebuilt"], "Rebuilt")
        quality, matched, timings = full.aggregate(data)
        steady.csv_write(args.output / "quality.csv", quality)
        steady.csv_write(args.output / "matched95.csv", matched)
        steady.csv_write(args.output / "dram-time-reference.csv", timings)
        summary, prev = full.comparison(matched, quality, args)
        (args.output / "STEADY-QUALITY-REPORT.md").write_text("\n".join([
            "# node2 千万 Laion 持续更新图质量", "",
            f"NUMA0，50 轮，每轮成功插入与删除各 {BATCH:,} 点。",
            f"初始 ID 替换率 {1-trace['initial_points_still_live']/BASE:.2%}。",
            "", *full.scan_table(matched), "", *summary, "", *prev, "",
        ]))
        steady.state(args, "COMPLETE")
    except Exception as error:
        steady.state(args, "STOPPED", error=str(error))
        raise


if __name__ == "__main__":
    os.environ["TZ"] = "America/Los_Angeles"
    import time
    time.tzset()
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--stage-only", action="store_true")
    a = p.parse_args()
    main(a.root, a.stage_only)
