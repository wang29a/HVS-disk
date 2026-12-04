"""Record NVMe3 and host counters while a paired query run is active."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time


def temperature(device):
    base = Path("/sys/class/nvme") / device
    paths = list(base.glob("hwmon/hwmon*/temp*_input"))
    paths += list(base.glob("device/hwmon/hwmon*/temp*_input"))
    readings = {}
    for path in paths:
        try:
            readings[str(path)] = int(path.read_text()) / 1000
        except (OSError, ValueError):
            pass
    return readings


def procs(pid):
    state = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            stats = (p / "stat").read_text()
            split = stats.rfind(")")
            fields = stats[split + 2:].split()
            if int(fields[6]) & 0x00200000:
                continue
            uid = p.stat().st_uid
            entry = dict(pid=int(p.name), ppid=int(fields[1]), uid=uid, cpu=int(fields[11]) + int(fields[12]),
                         name=stats[stats.find("(") + 1:split], start=int(fields[19]))
        except (OSError, ValueError, IndexError):
            continue
        try:
            parts = {k: int(v) for k, v in
                     (line.split(":") for line in (p / "io").read_text().splitlines())
                     if k in ("read_bytes", "write_bytes")}
        except (OSError, ValueError):
            parts = None
        entry["io"] = parts
        state[entry["pid"]] = entry
    owners = {pid}
    while True:
        before = len(owners)
        owners.update(e["pid"] for e in state.values() if e["ppid"] in owners)
        if len(owners) == before:
            break
    for entry in state.values():
        entry["benchmark"] = entry["pid"] in owners
    return state


def has_file_on_device(pid, device):
    try:
        with os.scandir("/proc/{}/fd".format(pid)) as handles:
            for handle in handles:
                try:
                    if handle.stat().st_dev == device:
                        return True
                except OSError:
                    continue
        return False
    except OSError:
        return None


def deltas(current, previous, device):
    users = defaultdict(lambda: {"cpu_jiffies": 0, "read_bytes": 0, "write_bytes": 0, "io_unreadable": 0})
    external_io = []
    for pid, now in current.items():
        if now["benchmark"]:
            continue
        row = users[now["uid"]]
        if now["io"] is None:
            row["io_unreadable"] += 1
        old = previous.get(pid)
        if old is None or old["start"] != now["start"]:
            continue
        row["cpu_jiffies"] += now["cpu"] - old["cpu"]
        if now["io"] is None or old["io"] is None:
            continue
        activity = {key: max(0, now["io"].get(key, 0) - old["io"].get(key, 0))
                    for key in ("read_bytes", "write_bytes")}
        for key, difference in activity.items():
            row[key] += difference
        if sum(activity.values()):
            external_io.append(dict(pid=pid, uid=now["uid"], name=now["name"],
                                    open_on_nvme=has_file_on_device(pid, device), **activity))
    external_io.sort(key=lambda item: item["read_bytes"] + item["write_bytes"], reverse=True)
    return dict(users), external_io[:20]


def run(args):
    disk_counters = Path("/sys/block") / (args.device + "n1") / "stat"
    previous_users = {}
    previous_disk = []
    previous_time = time.monotonic()
    filesystem = Path("/mnt/nvme3").stat().st_dev
    with args.output.open("a", buffering=1) as out:
        while True:
            start = time.monotonic()
            users = procs(args.runner_pid)
            cpu, external = deltas(users, previous_users, filesystem)
            disk = list(map(int, disk_counters.read_text().split()[:11]))
            interval = start - previous_time
            payload = dict(unix_s=time.time(), monotonic_s=start, interval_s=interval,
                           disk_stat=disk, external_users=cpu, external_io=external,
                           temperature_c=temperature(args.device), load=os.getloadavg())
            if previous_disk:
                payload["read_iops"] = (disk[0] - previous_disk[0]) / interval
                payload["write_iops"] = (disk[4] - previous_disk[4]) / interval
                payload["device_utilization"] = (disk[9] - previous_disk[9]) / (interval * 1000)
            out.write(json.dumps(payload) + "\n")
            previous_users, previous_disk, previous_time = users, disk, start
            time.sleep(max(0, 1 - (time.monotonic() - start)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("runner_pid", type=int)
    p.add_argument("--device", default="nvme3")
    run(p.parse_args())
