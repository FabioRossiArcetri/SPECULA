#!/bin/bash
# closed-loop ejection runs with 50 ms LIFT exposures (bright stars: magnitudes 8 and 14), smooth plate, one event per
# second, unchanged ANDES controller; then the analyses (references: eject_smooth.log at 100 ms m8, eject_m14_t100.log)
cd /home/frossi/andes_run || exit 1
ENV=/home/frossi/.conda/envs/base14
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
NAMES=$($ENV/bin/python fpcf/make_texp_runs.py pl=_smooth 8 50 14 50)
echo "runs: $NAMES"
bash fpcf/queue_runs.sh 16 $NAMES
for s in _m8_t50 _m14_t50; do $ENV/bin/python fpcf/analyze_eject.py $s > logs/eject$s.log 2>&1; done
echo "done $(date)"
