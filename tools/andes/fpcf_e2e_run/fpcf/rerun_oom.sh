#!/bin/bash
# after the m17 and t50 queues: rerun every run whose log shows a CUDA out-of-memory error at start, one at a time,
# on the GPU with more free memory; then redo the analyses of the affected suffixes.
cd /home/frossi/andes_run || exit 1
ENV=/home/frossi/.conda/envs/base14
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
until grep -q "^done" logs/queue_m17.log && grep -q "^done" logs/queue_t50.log; do sleep 60; done
RUNS=$(grep -l "OutOfMemoryError" logs/cl_*_m17_t*_smooth.log logs/cl_*_t50_smooth.log logs/fpcf_open_m17_*.log 2>/dev/null | xargs -n1 basename | sed "s/\.log$//")
echo "reruns: $RUNS"
for n in $RUNS; do
  mv logs/$n.log logs/$n.oom.log
  g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
  bash fpcf/run.sh fpcf/$n.yml $n $g
  sleep 60
done
sleep 60
for n in $RUNS; do while pgrep -f "[r]un_specula.py fpcf/$n.yml" >/dev/null; do sleep 30; done; done
for s in _m17_t100 _m17_t500 _m17_t500_p5 _m8_t50 _m14_t50; do
  $ENV/bin/python fpcf/analyze_eject.py $s > logs/eject$s.log 2>&1
done
echo "done $(date)"
