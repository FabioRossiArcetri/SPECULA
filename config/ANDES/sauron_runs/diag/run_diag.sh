#!/bin/bash
cd /home/frossi/andes_run
ENV=/home/frossi/.conda/envs/base14
export PYTHONPATH=/home/frossi/andes_run SPECULA_CPU=0 CUDA_VISIBLE_DEVICES=1
export LD_LIBRARY_PATH="$(ls -d $ENV/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr "\n" ":")$LD_LIBRARY_PATH"
B=config/ANDES
for v in norej 120rej; do
  $ENV/bin/python run_specula.py $B/andes_sauron_pl.yml $B/ov_sauron_pl_multiband.yml $B/ov_sauron_pl_tl_postao.yml gate/ov_gate_postao_4800.yml gate/diag/ov_diag_$v.yml > logs/diag_$v.log 2>&1
  echo "diag $v exit $? $(date +%T)"
done
echo DIAGDONE
