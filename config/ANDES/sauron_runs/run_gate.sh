#!/bin/bash
# Timeline runs with the gated piston loop, both capture ranges.
cd /home/frossi/andes_run || exit 1
ENV=/home/frossi/.conda/envs/base14
export PYTHONPATH=/home/frossi/andes_run
export SPECULA_CPU=0
export LD_LIBRARY_PATH="$(ls -d $ENV/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH"
$ENV/bin/python gate/make_gate.py || exit 1
B=config/ANDES
for span in 4800 8000; do
  for tag in atmo postao; do
    echo "=== gate $tag $span $(date +%T) ==="
    $ENV/bin/python run_specula.py $B/andes_sauron_pl.yml $B/ov_sauron_pl_multiband.yml \
        $B/ov_sauron_pl_tl_$tag.yml gate/ov_gate_${tag}_${span}.yml > logs/gate_${tag}_${span}.log 2>&1
    echo "gate $tag $span exit $? $(date +%T)"
  done
done
echo "gate runs done"
