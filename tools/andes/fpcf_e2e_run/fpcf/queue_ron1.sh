#!/bin/bash
# Rerun of all FPCF end-to-end runs with 1 e- read noise on the petal cameras (configs patched by patch_ron.py).
cd /home/frossi/andes_run || exit 1
bash fpcf/queue_runs.sh 16 $(cat fpcf/runs_ron1.txt)
echo "ron1 queue done $(date)"
