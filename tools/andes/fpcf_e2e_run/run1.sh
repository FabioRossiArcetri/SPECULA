#!/bin/bash
# Start one end-to-end run in the background, from the run directory, with the active Python environment:
#   cd <RUN_DIR>; bash <checkout>/tools/andes/fpcf_e2e_run/run1.sh <name> <gpu> [--overrides "<yaml>"]
# runs fpcf/<name>.yml on GPU <gpu>; log in logs/<name>.log, results in output/<name>/<timestamp>/.
[ -f "fpcf/$1.yml" ] || { echo "no fpcf/$1.yml here: run from the run directory"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" > /dev/null
N=$1; G=$2; shift 2
CUDA_VISIBLE_DEVICES=$G setsid nohup python "$E2E/run_specula.py" "fpcf/$N.yml" "$@" > "logs/$N.log" 2>&1 < /dev/null &
echo "started $N on GPU $G, pid $!"
