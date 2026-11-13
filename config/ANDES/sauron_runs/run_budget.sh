#!/bin/bash
# Residual budget, source attribution: no atmosphere (M1 + M2 only), atmosphere only (no M1, M2).
cd /home/frossi/andes_run || exit 1
ENV=/home/frossi/.conda/envs/base14
export PYTHONPATH=/home/frossi/andes_run
export SPECULA_CPU=0
export LD_LIBRARY_PATH="$(ls -d $ENV/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH"
B=config/ANDES
for c in noatmo atmo; do
  echo "=== budget $c $(date +%T) ==="
  $ENV/bin/python run_specula.py $B/andes_sauron_pl.yml $B/ov_sauron_pl_multiband.yml gate/ov_budget_$c.yml \
      > logs/budget_$c.log 2>&1
  echo "budget $c exit $? $(date +%T)"
done
echo "budget runs done"
