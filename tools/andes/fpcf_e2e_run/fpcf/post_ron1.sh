#!/bin/bash
# After queue_ron1.sh: all analyses of the read-noise rerun (logs in logs/, results in fpcf/).
cd /home/frossi/andes_run || exit 1
while pgrep -f "[q]ueue_ron1.sh" >/dev/null; do sleep 60; done
ENV=/home/frossi/.conda/envs/base14
export PYTHONPATH=/home/frossi/andes_run OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_LIBRARY_PATH="$(ls -d $ENV/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr "\n" ":")$LD_LIBRARY_PATH"
P=$ENV/bin/python
echo "post start $(date)"
# hold runs: co-added exposures (GPU LIFT offline), 4 per GPU, in the background
i=0
for m in 8 14 16 17; do for s in "" _plate; do
  $P fpcf/eval_integ.py fpcf_hold_m$m$s $((i%2)) > logs/integ_m$m$s.log 2>&1 &
  i=$((i+1))
done; done
# open loop: truth, then the estimators
for t in m8 m14 m17; do for s in "" _plate _smooth; do $P fpcf/analyze_truth.py $t$s > logs/truth_$t$s.log 2>&1; done; done
for t in m8 m14 m17; do
  $P fpcf/eval_open.py $t 3 1 > logs/eval_$t.log 2>&1
  $P fpcf/eval_plate.py $t > logs/eval_plate_$t.log 2>&1
  $P fpcf/eval_smooth.py $t > logs/eval_smooth_$t.log 2>&1
done
for t in m8 m14; do $P fpcf/hybrid.py $t > logs/hybrid_$t.log 2>&1; done
# closed loop
for s in "" _m8_t50 _m14_t50 _m14_t100 _m14_t500 _m14_t500_p5 _m16_t100 _m16_t500 _m16_t500_p5 _m17_t100 _m17_t500 _m17_t500_p5; do
  $P fpcf/analyze_eject.py $s > logs/eject$s.log 2>&1
done
for t in s065m8 sq30 sq30_plate rnd20 rnd20c rnd3o rnd3o_plate rnd3n rnd3t rnd3t_plate rnd3s20 rnd3s30; do
  $P fpcf/analyze_closed.py $t open lift fpcf > logs/closed_$t.log 2>&1
done
wait
$P fpcf/eval_integ.py summary > logs/integ_summary.log 2>&1
echo "post done $(date)"
