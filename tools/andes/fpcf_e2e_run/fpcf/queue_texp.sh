#!/bin/bash
# closed-loop ejection runs vs exposure time and magnitude, smooth plate, then the analyses
cd /home/frossi/andes_run || exit 1
ENV=/home/frossi/.conda/envs/base14
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
NAMES=$($ENV/bin/python fpcf/make_texp_runs.py pl=_smooth 14 100 14 500 16 100 16 500)
echo "runs: $NAMES"
bash fpcf/queue_runs.sh 16 $NAMES
for s in _m14_t100 _m14_t500 _m16_t100 _m16_t500; do
  $ENV/bin/python fpcf/analyze_eject.py $s > logs/eject$s.log 2>&1
done
echo "done $(date)"
