import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from build import use_coordinate_size_in_stats
from campaign import preflight

root, archive = map(Path,sys.argv[1:])
build = root/"build-final"
audit = root/"coordinate-stats-audit"
audit.mkdir()
src = build/"src/dram_driver.cpp"
shutil.copyfile(src,audit/src.name)
use_coordinate_size_in_stats(src)
with (build/"build.log").open() as f:
    cmd=shlex.split(f.readline())
candidate=build/"driver-coordinate-stats"
cmd[cmd.index("-o")+1]=str(candidate)
with (audit/"build.log").open("w") as f:
    subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
preflight(audit,archive,candidate)
test=json.loads((audit/"coordinate-gate/parity.json").read_text())
assert test["graph_bytes_equal"] and test["query_fingerprints_equal"]
with (root/"status.json").open() as f:
    assert json.load(f)["state"]=="TRAINING_DATA_PQ"
shutil.copy2(build/"driver",audit/"driver-original")
os.replace(candidate,build/"driver")
print(test,flush=True)
