#!/bin/bash
# wait for the fpcf_hold runs, then evaluate them (4 per GPU) and print the summary
cd /home/frossi/andes_run
while pgrep -f "[r]un_specula.py fpcf/fpcf_hold" >/dev/null; do sleep 30; done
ENV=/home/frossi/.conda/envs/base14
export PYTHONPATH=/home/frossi/andes_run OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_LIBRARY_PATH="$(ls -d $ENV/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr "\n" ":")$LD_LIBRARY_PATH"
i=0
for m in 8 14 16 17; do for s in "" _plate; do
  $ENV/bin/python fpcf/eval_integ.py fpcf_hold_m$m$s $((i%2)) > logs/integ_m$m$s.log 2>&1 &
  i=$((i+1))
done; done
wait
$ENV/bin/python fpcf/eval_integ.py summary > logs/integ_summary.log 2>&1
echo done
