#!/usr/bin/env bash
# Install on a CRC login node; run computation only through the job scripts.
source /software/Modules/5.6.1/init/bash
set -euo pipefail
umask 077
BP_WORK=${BP_WORK:-"$HOME/bad-blood-crc"}
BP_CHECKOUT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$BP_WORK"/{logs,data,manifests,runs,environment}
module load python/3.12.15
if [[ ! -x "$BP_WORK/venv/bin/python" ]]; then
  python3 -m venv "$BP_WORK/venv"
fi
"$BP_WORK/venv/bin/python" -m pip install --no-cache-dir \
  torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
"$BP_WORK/venv/bin/python" -m pip install --no-cache-dir \
  -r "$BP_CHECKOUT/deployment/crc/requirements.txt"
"$BP_WORK/venv/bin/python" -m pip check
"$BP_WORK/venv/bin/python" -m pip freeze > "$BP_WORK/environment/installed.txt"
if [[ ! -f "$BP_WORK/data/pulsedb_official_subsets.zip" ]]; then
  curl --fail --location --retry 5 --continue-at - \
    --output "$BP_WORK/data/pulsedb_official_subsets.zip.part" \
    'https://www.kaggle.com/api/v1/datasets/download/weinanwangrutgers/pulsedb-balanced-training-and-testing'
  "$BP_WORK/venv/bin/python" - "$BP_WORK/data" <<'PY'
from pathlib import Path
import sys
import zipfile
data = Path(sys.argv[1])
partial = data / "pulsedb_official_subsets.zip.part"
with zipfile.ZipFile(partial) as archive:
    required = {"VitalDB_Train_Subset.mat", "VitalDB_CalFree_Test_Subset.mat", "VitalDB_AAMI_Test_Subset.mat"}
    if not required <= {Path(n).name for n in archive.namelist()}:
        raise SystemExit("Downloaded archive lacks the required VitalDB subsets")
partial.rename(data / "pulsedb_official_subsets.zip")
PY
fi
