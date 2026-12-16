#!/bin/bash
# usage: bash fpcf/queue_runs.sh MAXJ name1 name2 ...   (run from anywhere on sauron)
# Starts fpcf/<name>.yml with fpcf/run.sh, alternating the two GPUs, keeping at most MAXJ SPECULA runs on the
# machine (all of them, also those started elsewhere); returns when all its runs have finished.
cd /home/frossi/andes_run || exit 1
MAXJ=$1; shift
i=0
for n in "$@"; do
  while [ "$(pgrep -fc '[r]un_specula.py')" -ge "$MAXJ" ]; do sleep 30; done
  bash fpcf/run.sh fpcf/$n.yml $n $((i % 2)); i=$((i + 1)); sleep 20
done
sleep 60
for n in "$@"; do while pgrep -f "[r]un_specula.py fpcf/$n.yml" >/dev/null; do sleep 30; done; done
echo "queue done $(date)"
