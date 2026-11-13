#!/bin/bash
# Steady closed-loop table on the sauron ANDES chain (no ejections): closed form 0.8" and 0.6", cubic OMP 0.8",
# and the piston loop open at 0.8". Gated piston loop, gain 0.3, 1.2 s.
cd /home/frossi/andes_run || exit 1
ENV=/home/frossi/.conda/envs/base14
export PYTHONPATH=/home/frossi/andes_run
export SPECULA_CPU=0
export LD_LIBRARY_PATH="$(ls -d $ENV/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH"
B=config/ANDES
for c in cf_08 omp_08 cf_06 open_08; do
  echo "=== loop $c $(date +%T) ==="
  $ENV/bin/python run_specula.py $B/andes_sauron_pl.yml $B/ov_sauron_pl_multiband.yml gate/ov_loop_$c.yml \
      > logs/loop_$c.log 2>&1
  echo "loop $c exit $? $(date +%T)"
done
echo "loop runs done"
