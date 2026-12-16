#!/bin/bash
# Run a list of end-to-end runs, alternating the two GPUs, at most MAXJ of YOUR SPECULA runs at a time;
# returns when they have all finished. From the run directory, with the Python environment active:
#   bash <checkout>/tools/andes/fpcf_e2e_run/queue.sh MAXJ name1 name2 ...
# e.g.  bash $E2E/queue.sh 4 $(tr -s ' ' '\n' < fpcf/runs_ron1.txt | grep '^cl_lift_ej')
HERE=$(dirname "${BASH_SOURCE[0]}")
MAXJ=$1; shift
mine() { pgrep -u "$USER" -fc "[r]un_specula.py fpcf/"; }
i=0
for n in "$@"; do
  while [ "$(mine)" -ge "$MAXJ" ]; do sleep 30; done
  bash "$HERE/run1.sh" "$n" $((i % 2)); i=$((i + 1)); sleep 20
done
while [ "$(mine)" -gt 0 ]; do sleep 30; done
echo "queue done $(date)"
