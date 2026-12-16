#!/bin/bash
# usage: bash fpcf/runpy.sh <logname> <script> [args...]  (numpy limited to 4 threads on the shared machine)
cd /home/frossi/andes_run || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
LOG=$1; shift
setsid nohup /home/frossi/.conda/envs/base14/bin/python "$@" > logs/$LOG.log 2>&1 < /dev/null &
echo "started pid $!"
