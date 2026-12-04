#!/usr/bin/env bash
set -euo pipefail
p=$1
s=$2
export LC_ALL=C PYTHONIOENCODING=utf8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8 OMP_THREAD_LIMIT=8
export PYTHONPATH="$s/source"
awk '$1 < 6 || ($1 == 6 && $2 == "insert")' "$s/results/G1.plan" > "$p/G1-through-round6.plan"
python3 -u - "$p" "$s" <<'PY'
import json,subprocess,sys
from pathlib import Path
from prepare_full_steady import verify,load
from run_smoke import write
p,s=map(Path,sys.argv[1:])
try:
    write(p,"replay-status",dict(state="VERIFYING"))
    former=load(s/"results/manifest.json")
    verify(s/"inputs/trajectory.json",former["trajectory"])
    verify(s/"inputs/input-identity.json",former["input_identity"])
    t=load(s/"inputs/trajectory.json")["sha256"]
    f=load(s/"inputs/input-identity.json")
    for kind in ("x","y","delete"):
        for step in range(1,7):
            name="{}-{:02d}.bin".format(kind,step)
            verify(s/"inputs"/name,t[name] if kind=="delete" else f["truth_and_inserts"][name])
    for name,sha in load(Path("/mnt/pmem2/wz-pq-update-laion-full-20261201/inputs/initial/identity.json"))["hashes"].items():
        if name!="pack.log":
            verify(s/"inputs/initial"/name,sha)
    verify(s/"inputs/initial/coordinates.pages",f["initial_coordinates"])
    args=json.loads((s/"results/G1.log").read_text().splitlines()[0])
    args[3]=str(p/"trace-build/diagnostic-driver")
    args[10]=str(p/"G1-through-round6.plan")
    args[12]=str(p/"G1.jsonl")
    args+=["--zero-incoming-trace",str(p/"failed-insertions.jsonl"),"--zero-incoming-trace-from","10642155"]
    write(p,"replay-status",dict(state="REPLAYING"))
    with (p/"G1.log").open("w") as f:
        print(json.dumps(args),file=f,flush=True)
        result=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode==0:
        write(p,"replay-status",dict(state="NOT_REPRODUCED",exit_code=0))
        sys.exit(0)
    if "insert cannot commit: no incoming edge after protected reverse insertion" not in (p/"G1.log").read_text() or not (p/"failed-insertions.jsonl").is_file():
        raise RuntimeError("executor stopped without the requested stage-6 zero-incoming trace")
    write(p,"replay-status",dict(state="ANALYZING_FAILURE",exit_code=result.returncode))
    subprocess.run(["numactl","--physcpubind=56-63","--membind=2","python3","-u",str(p/"source/analyze.py"),str(s/"inputs"),str(p),"--failure-trace",str(p/"failed-insertions.jsonl")],check=True)
    write(p,"replay-status",dict(state="DIAGNOSED",cause_gate=load(p/"failure-analysis.json")["gate"]))
except Exception as error:
    write(p,"replay-status",dict(state="STOPPED",reason=str(error)))
    raise
PY
