"""Measure exact coexistence in the frozen trajectory and inspect failed insertions."""

import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path

import numpy as np

from prepare_full_steady import BASE, BATCH, FROZEN, ROUNDS, UNIVERSE, load, verify
from prepare_smoke import digest, matrix
from run_smoke import write

CHUNK = 8192
NEAR = 1e-6


def inputs(root):
    trace = load(root / "trajectory.json")
    for name, sha in trace["sha256"].items():
        verify(root / name, sha)
    original = verify(FROZEN / "shared/xy.pages", load(root / "input-identity.json")["canonical_coordinates"])
    return (matrix(root / "tag-to-ln-row.bin", "<u4").ravel(),
            matrix(root / "death-round.bin", "<u2").ravel(),
            np.memmap(original, mode="r", dtype="<f4", shape=(UNIVERSE, 1024)))


def hash_groups(coords):
    """Hash canonical float bytes, then compare vectors before merging groups."""
    primary = {}
    collisions = {}
    groups = np.empty(len(coords), dtype="<u4")
    for start in range(0, len(coords), CHUNK):
        block = np.array(coords[start:start+CHUNK], copy=True)
        block[block == 0] = 0
        for offset, v in enumerate(block):
            row = start + offset
            key = hashlib.blake2b(v, digest_size=16).digest()
            peer = primary.setdefault(key, row)
            if peer != row and not np.array_equal(coords[peer], v):
                bucket = collisions.setdefault(key, [])
                peer = next((candidate for candidate in bucket if np.array_equal(coords[candidate], v)), row)
                if peer == row:
                    bucket.append(row)
            groups[row] = peer
    return groups, len(primary) + sum(len(group) for group in collisions.values())


def duplicates(root, output):
    source, death, coords = inputs(root)
    groups, distinct = hash_groups(coords)
    group_by_tag = groups[source]
    live = np.bincount(group_by_tag[:BASE], minlength=UNIVERSE)
    rows = []
    for step in range(1, ROUNDS+1):
        first = BASE + (step-1)*BATCH
        group = group_by_tag[first:first+BATCH]
        counts = Counter(group.tolist())
        prior = sum(count for gid, count in counts.items() if live[gid] > 0)
        intra = sum(count-1 for gid, count in counts.items() if live[gid] == 0)
        rows.append(dict(round=step, inserted=BATCH, duplicates=prior+intra,
                         with_prior_live=prior, only_same_batch=intra))
        np.add.at(live, group, 1)
        gone = matrix(root / ("delete-%02d.bin" % step), "<u4").ravel()
        if not (death[gone] == step).all():
            raise RuntimeError("deletion trace disagrees with tag lifetime")
        np.add.at(live, group_by_tag[gone], -1)
        if live.sum() != BASE or live.min() < 0:
            raise RuntimeError("invalid live duplicate counts")
    with (output / "duplicates-by-round.csv").open("w", newline="") as stream:
        csv_out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        csv_out.writeheader()
        csv_out.writerows(rows)
    write(output, "duplicate-result", dict(distinct_original_vectors=distinct,
          duplicate_insertions=sum(r["duplicates"] for r in rows), trajectory_sha256=digest(root / "trajectory.json"),
          convention="both 512D float vectors equal, signed zeros normalized and hash matches compared",
          rounds=rows))


def nearest(coords, source, qtag, live):
    query = coords[source[qtag]].astype("f8")
    keys = ("x", "y", "balanced")
    best = {key: (float("inf"), 0, 0., 0.) for key in keys}
    exact_count = near_count = 0
    examples = []
    for start in range(0, len(live), CHUNK):
        tags = live[start:start+CHUNK]
        delta = coords[source[tags]].astype("f8") - query
        dx, dy = [np.sqrt(np.einsum("ij,ij->i", d, d)) for d in (delta[:, :512], delta[:, 512:])]
        for key, score in zip(keys, (dx, dy, 0.5*dx+0.5*dy)):
            where = np.lexsort((tags, score))[0]
            candidate = (float(score[where]), int(tags[where]), float(dx[where]), float(dy[where]))
            if candidate[:2] < best[key][:2]:
                best[key] = candidate
        close = (dx <= NEAR) & (dy <= NEAR)
        exact_count += int(np.count_nonzero((dx == 0) & (dy == 0)))
        near_count += int(np.count_nonzero(close))
        for j in np.flatnonzero(close)[:max(0, 20-len(examples))]:
            examples.append(dict(tag=int(tags[j]), original_ln_row=int(source[tags[j]]), x=float(dx[j]), y=float(dy[j])))
    return dict(nearest={key: dict(tag=tag, original_ln_row=int(source[tag]), x=x, y=y, score=score)
                         for key, (score, tag, x, y) in best.items()},
                exact_matches=exact_count, within_1e_6_both=near_count, examples=examples)


def failure(root, output, trace):
    import json
    source, death, coords = inputs(root)
    found = []
    for line in trace.read_text().splitlines():
        row = json.loads(line)
        tag = row["tag"]
        step = (tag-BASE)//BATCH+1
        start = BASE+(step-1)*BATCH
        fixed = np.flatnonzero(death[:start] >= step)
        live = np.unique(np.concatenate((fixed, row.pop("visible_round_tags")))).astype("<u4")
        if tag in live:
            raise RuntimeError("uncommitted failure appears in its live snapshot")
        outgoing = [t[0] for t in row["outgoing"]]
        reverse = row["reverse"]
        evidence = bool(outgoing) and outgoing == [r["target"] for r in reverse] and all(
            r["repruned"] and not r["raw_selected"] and not r["final_selected"] for r in reverse)
        for r in reverse:
            if r["raw_selected"]:
                r["reason"] = "removed_by_guard" if not r["final_selected"] else "selected_by_reprune"
            elif not r["repruned"]:
                r["reason"] = "retained_without_reprune" if r["final_selected"] else "not_repruned"
            elif not r["passes"]:
                r["reason"] = "degree_limit_before_candidate"
            elif max(p["width"] for p in r["passes"]) < 0.1:
                r["reason"] = "surviving_interval_below_minimum"
            else:
                r["reason"] = "excluded_in_acar_layer_selection"
        row.update(round=step, original_ln_row=int(source[tag]), recycled=tag >= UNIVERSE, all_raw_reprunes_rejected=evidence,
                   visible_points_at_trace=len(live), **nearest(coords, source, tag, live))
        found.append(row)
    if not found:
        raise RuntimeError("no insertion reached the zero-incoming check during replay")
    write(output, "failure-analysis", dict(events=found, gate=all(row["all_raw_reprunes_rejected"] for row in found)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--failure-trace", type=Path)
    opts = parser.parse_args()
    if opts.failure_trace:
        failure(opts.input, opts.output, opts.failure_trace)
    else:
        duplicates(opts.input, opts.output)
