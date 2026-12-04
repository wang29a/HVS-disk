"""Recover the exact archived insertion vectors from their stable original tags."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from delete_summary import digest


N = 10_642_155
START = 10_142_154  # Share only complete pages with the original-ID image.
RECORD = 4096
CASES = ("G1-insert", "G3-final-insert")


def prepare(output, source, campaign):
    expected = json.loads((campaign / "STAGE1-MANIFEST.json").read_text())["artifacts"]["shared/xy.pages"]["sha256"]
    if digest(source) != expected:
        raise ValueError("source coordinates do not match the frozen image")
    prefix = hashlib.sha256()
    with source.open("rb") as stream:
        remaining = START * RECORD
        while remaining:
            chunk = stream.read(min(remaining, 2**21))
            if not chunk:
                raise ValueError("short common coordinate prefix")
            prefix.update(chunk)
            remaining -= len(chunk)
    coords = np.memmap(source, dtype="u1", mode="r", shape=(N, RECORD))
    proofs = {}
    for case in CASES:
        root = campaign / "final" / case
        stamp = json.loads((root / "identity.json").read_text())
        if digest(root / "tags.u64") != stamp["files"]["tags.u64"]:
            raise ValueError("tag identity differs from the archive")
        tags = np.fromfile(root / "tags.u64", dtype="<u8")
        if (len(tags) != N or not np.array_equal(tags[:START], np.arange(START)) or
                not np.array_equal(np.sort(tags[START:]), np.arange(START, N))):
            raise ValueError("tag order does not permit exact original-vector recovery")
        dest = output / (case + "-coord-suffix.pages")
        total = prefix.copy()
        with dest.open("wb") as stream:
            for first in range(START, N, 8192):
                batch = coords[tags[first:first + 8192]]
                total.update(batch)
                batch.tofile(stream)
            pad = bytes(RECORD)
            total.update(pad)
            stream.write(pad)
        sha = total.hexdigest()
        if sha != stamp["coordinates_sha256"]:
            raise ValueError("recovered coordinate image differs from the exact archived bytes: " + case)
        proofs[case] = dict(suffix=str(dest), suffix_sha256=digest(dest), full_sha256=sha,
                            prefix_bytes=START * RECORD, extent=source.stat().st_size)
    (output / "coordinate-suffixes.json").write_text(json.dumps(proofs, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("output", "coordinates", "campaign"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    prepare(args.output, args.coordinates, args.campaign)
