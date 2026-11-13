#!/bin/bash
# History runs, ejections every 50 ms, gated piston loop. Waits for the gate timeline runs first.
cd /home/frossi/andes_run || exit 1
until grep -q "gate runs done" logs/gate_driver.log 2>/dev/null; do sleep 20; done
ENV=/home/frossi/.conda/envs/base14
export PYTHONPATH=/home/frossi/andes_run
export SPECULA_CPU=0
export LD_LIBRARY_PATH="$(ls -d $ENV/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH"
$ENV/bin/python gate/make_ejections_50ms.py || exit 1
B=config/ANDES
for n in 1 2 5; do
  echo "=== eject50 $n $(date +%T) ==="
  $ENV/bin/python run_specula.py $B/andes_sauron_pl.yml $B/ov_sauron_pl_multiband.yml \
      $B/ov_sauron_pl_eject$n.yml gate/ov_gate_eject$n.yml > logs/eject50_$n.log 2>&1
  echo "eject50 $n exit $? $(date +%T)"
done
echo "eject50 runs done"
