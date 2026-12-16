#!/bin/bash
# magnitude-17 additions (run from anywhere on sauron): open loop with the even Zernike and smooth plates (the defocus
# run fpcf_open_m17 exists), closed-loop ejections with the smooth plate at 100/500 ms (one event per second) and at
# 500 ms with one event every 5 s; then truth, open-loop evaluations and ejection analyses.
cd /home/frossi/andes_run || exit 1
ENV=/home/frossi/.conda/envs/base14
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=/home/frossi/andes_run
for pl in plate smooth; do
  sed -e 's/^  magnitude: 14.0$/  magnitude: 17.0/' -e "s|fpcf_open_m14_$pl/|fpcf_open_m17_$pl/|" \
      -e 's/fpcf_open_hist_m14$/fpcf_open_hist_m17/' fpcf/fpcf_open_m14_$pl.yml > fpcf/fpcf_open_m17_$pl.yml
  [ "$(diff fpcf/fpcf_open_m14_$pl.yml fpcf/fpcf_open_m17_$pl.yml | grep -c '^>')" = 3 ] || { echo "sed check failed $pl"; exit 1; }
done
N1=$($ENV/bin/python fpcf/make_texp_runs.py pl=_smooth 17 100 17 500)
N2=$($ENV/bin/python fpcf/make_slow_runs.py 5 500 17)
echo "runs: fpcf_open_m17_plate fpcf_open_m17_smooth $N1 $N2"
bash fpcf/queue_runs.sh 16 fpcf_open_m17_plate fpcf_open_m17_smooth $N1 $N2
for pl in plate smooth; do $ENV/bin/python fpcf/analyze_truth.py m17_$pl > logs/truth_m17_$pl.log 2>&1; done
$ENV/bin/python fpcf/eval_plate.py m17 > logs/eval_plate_m17.log 2>&1
$ENV/bin/python fpcf/eval_smooth.py m17 > logs/eval_smooth_m17.log 2>&1
for s in _m17_t100 _m17_t500 _m17_t500_p5; do $ENV/bin/python fpcf/analyze_eject.py $s > logs/eject$s.log 2>&1; done
echo "done $(date)"
