#!/bin/bash
# Retrain at 150 nm: wait for the PLREC exports, install them, point the chain at them, rerun every lantern run.
cd /home/frossi/andes_run || exit 1
P=/raid1/frossi/dev/work/PLREC; SP=/raid1/frossi/dev/SPECULA-pl/calib/pl_rec
until grep -q CHAIN150DONE $P/logs/chain150.out; do sleep 30; done
grep -q EXPORT_CF_OK $P/logs/chain150.out && grep -q EXPORT_OMP_OK $P/logs/chain150.out || { echo "exports FAILED"; exit 1; }
cp $SP/pl19_1200_closed_form_ao150_1100_1300_10nm.npz $SP/pl19_1200_ao150_k1282_1100_1300_10nm.npz calib_sauron/pl_rec/
sed -i "s/pl19_1200_closed_form_ao120_1100_1300_10nm/pl19_1200_closed_form_ao150_1100_1300_10nm/; s/fitted on the 120 nm AO dataset/fitted on the 150 nm AO dataset/" config/ANDES/andes_sauron_pl.yml
sed -i "s/pl19_1200_ao120_k1282_1100_1300_10nm/pl19_1200_ao150_k1282_1100_1300_10nm/" gate/ov_loop_omp_08.yml
grep -n "ao1[25]0" config/ANDES/andes_sauron_pl.yml gate/ov_loop_omp_08.yml
echo "=== start $(date +%T)"
bash gate/run_gate.sh > logs/gate_driver.log 2>&1; tail -2 logs/gate_driver.log
bash gate/run_eject50.sh > logs/eject50_driver.log 2>&1; tail -2 logs/eject50_driver.log
sed "s/for c in cf_08 omp_08 cf_06 open_08/for c in cf_08 omp_08 cf_06/" gate/run_loop.sh > gate/run_loop150.sh
bash gate/run_loop150.sh > logs/loop_driver.log 2>&1; tail -2 logs/loop_driver.log
bash gate/run_budget.sh > logs/budget_driver.log 2>&1; tail -2 logs/budget_driver.log
echo "ALL150DONE $(date +%T)"
