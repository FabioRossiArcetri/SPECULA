#!/bin/bash
# closed-loop ejection runs with one event every 5 s, 500 ms LIFT exposures, smooth plate, magnitudes 14 and 16
cd /home/frossi/andes_run || exit 1
ENV=/home/frossi/.conda/envs/base14
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
NAMES=$($ENV/bin/python fpcf/make_slow_runs.py 5 500 14 16)
echo "runs: $NAMES"
bash fpcf/queue_runs.sh 16 $NAMES
for s in _m14_t500_p5 _m16_t500_p5; do
  $ENV/bin/python fpcf/analyze_eject.py $s > logs/eject$s.log 2>&1
done
echo "done $(date)"
