#!/bin/bash
# Smooth-plate end-to-end chain, queued after the integration-time evaluation (run from anywhere on sauron):
# calibration -> constants; open loop m8/m14 -> truth + defocus-vs-smooth evaluation; closed-loop ejection runs.
cd /home/frossi/andes_run || exit 1
ENV=/home/frossi/.conda/envs/base14
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/home/frossi/andes_run
until grep -q done logs/after_hold.log 2>/dev/null; do sleep 60; done
echo "start $(date)"
r() { bash fpcf/run.sh fpcf/$1.yml $1 $2; }
waitfor() { while pgrep -f "[r]un_specula.py fpcf/$1" >/dev/null; do sleep 30; done; }
[ -f fpcf/models_smooth.pkl ] || r fpcf_calib_smooth 0
r fpcf_open_m8_smooth 1; r fpcf_open_m14_smooth 0
r cl_lift_ej1_smooth 1; r cl_lift_ej2_smooth 0; r cl_lift_ej5_smooth 1
if [ ! -f fpcf/models_smooth.pkl ]; then
  sleep 60; waitfor fpcf_calib_smooth
  $ENV/bin/python fpcf/fit_calib_smooth.py > logs/fit_calib_smooth.log 2>&1 || { echo "fit failed $(date)"; exit 1; }
  echo "constants $(date)"
fi
r cl_fpcf_ej1_smooth 0; r cl_fpcf_ej2_smooth 1; r cl_fpcf_ej5_smooth 0
waitfor fpcf_open_m
for m in m8 m14; do
  $ENV/bin/python fpcf/analyze_truth.py ${m}_smooth > logs/truth_${m}_smooth.log 2>&1
  $ENV/bin/python fpcf/eval_smooth.py $m > logs/eval_smooth_$m.log 2>&1
done
echo "open loop $(date)"
sleep 60; waitfor "cl_.*_ej._smooth"
$ENV/bin/python fpcf/analyze_eject.py > logs/eject_smooth.log 2>&1
echo "done $(date)"
