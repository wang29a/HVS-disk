"""Use the project's empty NVMe3 reservation while preserving measured free space."""
from contextlib import contextmanager
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from prepare_laion2m import GIB
from run_smoke import write


FLOOR = 20 * GIB
ALIGN = 2**20


def require_device(root):
    import subprocess
    device = subprocess.check_output(
        ["findmnt", "-n", "-o", "SOURCE", "--target", str(root)], encoding="ascii").strip()
    if device != "/dev/nvme3n1":
        raise RuntimeError("expected NVMe3 staging: " + device)


@contextmanager
def capacity(root, required, record_dir, marker):
    """Caller keeps the benchmark lock and releases its own images before returning."""
    require_device(root)
    free = shutil.disk_usage(root).free
    if free < FLOOR:
        raise RuntimeError(f"actual free space is below 20 GiB before staging: {free}")
    shortfall = required + FLOOR - free
    if shortfall <= 0:
        yield
        return
    amount = (shortfall + ALIGN - 1) // ALIGN * ALIGN
    reserve = root.parent / ".space-reserve"
    ledger_path = reserve / "reservation.json"
    with (reserve / "reserve.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(ledger_path.read_text())
        path = reserve / "hvs-experiments-20261113.reserve"
        info = path.lstat()
        before = info.st_size
        if (str(path) != ledger["path"] or path.is_symlink() or not path.is_file()
                or info.st_nlink != 1 or info.st_uid != os.getuid()
                or before != ledger["logical_GiB"] * GIB
                or info.st_blocks * 512 != ledger["allocated_GiB"] * GIB
                or info.st_blocks * 512 < before
                or "contains no experiment data" not in ledger["purpose"]):
            raise RuntimeError("empty project reserve identity did not verify")
        # XFS may charge an extent-tree block in addition to the preallocated
        # bytes. The allocated-byte ledger and the absence of written extents
        # verify the reservation without treating that block as file content.
        with path.open("rb") as stream:
            try:
                os.lseek(stream.fileno(), 0, os.SEEK_DATA)
            except OSError as error:
                if error.errno != errno.ENXIO:
                    raise
            else:
                raise RuntimeError("project reserve contains a written data extent")
        after = before - amount
        if after < 0:
            raise RuntimeError(f"NVMe3 needs {required} bytes plus 20 GiB free; the reserve is insufficient")
        movement = dict(before=before, after=after, restored=False, marker=marker,
                        disk_before=free, required_bytes=required)
        write(record_dir, marker + "-reserve", movement)

        def record(action):
            stat = path.stat()
            now = time.time()
            ledger.update(logical_GiB=stat.st_size / GIB, allocated_GiB=stat.st_blocks * 512 / GIB, updated_unix=now)
            ledger["releases"].append(dict(bytes=amount, time=now, purpose=marker, action=action))
            write(reserve, "reservation", ledger)

        with path.open("r+b") as stream:
            stream.truncate(after)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            record("release")
            if shutil.disk_usage(root).free < required + FLOOR:
                raise RuntimeError("NVMe3 free space changed while acquiring the reserve")
            yield
        finally:
            if path.stat().st_size != after or shutil.disk_usage(root).free < amount + FLOOR:
                raise RuntimeError(f"could not safely restore the project reservation; consult {record_dir}")
            with path.open("r+b") as stream:
                os.posix_fallocate(stream.fileno(), after, amount)
                os.fsync(stream.fileno())
            record("restore")
            movement["restored"] = True
            write(record_dir, marker + "-reserve", movement)
