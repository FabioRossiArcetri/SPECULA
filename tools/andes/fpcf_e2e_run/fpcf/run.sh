#!/bin/bash
# usage: bash fpcf/run.sh <config.yml> <logname> <gpu> [extra yml overrides...]
cd /home/frossi/andes_run || exit 1
mkdir -p logs
ENV=/home/frossi/.conda/envs/base14
export PYTHONPATH=/home/frossi/andes_run
export SPECULA_CPU=0
export CUDA_VISIBLE_DEVICES=$3
export LD_LIBRARY_PATH="$(ls -d $ENV/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH"
CFG=$1; LOG=$2; shift 3
setsid nohup $ENV/bin/python run_specula.py $CFG "$@" > logs/$LOG.log 2>&1 < /dev/null &
echo "started pid $!"
