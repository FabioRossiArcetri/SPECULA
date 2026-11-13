#!/bin/bash
# One DM: rerun every lantern run with the petal command on M4. Two queues, one per GPU.
cd /home/frossi/andes_run || exit 1
echo "=== onedm start $(date +%T)"
( export CUDA_VISIBLE_DEVICES=0
  bash gate/run_gate.sh > logs/gate_driver.log 2>&1; tail -1 logs/gate_driver.log
  bash gate/run_eject50.sh > logs/eject50_driver.log 2>&1; tail -1 logs/eject50_driver.log
  echo "QUEUE_A_DONE $(date +%T)" ) &
( until grep -q DIAGDONE logs/diag.out; do sleep 15; done
  export CUDA_VISIBLE_DEVICES=1
  bash gate/run_loop150.sh > logs/loop_driver.log 2>&1; tail -1 logs/loop_driver.log
  bash gate/run_budget.sh > logs/budget_driver.log 2>&1; tail -1 logs/budget_driver.log
  echo "QUEUE_B_DONE $(date +%T)" ) &
wait
echo "ONEDMDONE $(date +%T)"
