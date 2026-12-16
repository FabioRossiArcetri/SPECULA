# ANDES dual-LIFT petal loop: end-to-end runs on sauron

This folder holds the code that the ANDES petal-sensing end-to-end runs use on top of SPECULA:

- `fpcf_e2e/`: a SPECULA plugin package with `LiftPlate`, the LIFT estimator with a phase plate as diversity (in place of defocus).
- `fpcf/`: the scripts that generated, ran and analysed the runs, plus the closed-form estimator library `fpcf_lib.py`.
- `run_specula.py`: the launcher.

The SPECULA objects the runs need are in this branch (`andes-fpcf-e2e`): `Lift`, `PetalController`, `FpcfEstimator`, and the read noise of the petal cameras.

The configurations, calibration data, plates and disturbance histories live on sauron, in `/home/frossi/andes_run`, readable by the `andes` group. The steps below run the LIFT cases from a private copy of the configurations. Nothing is written into `/home/frossi`.

## Requirements

- An account on sauron in the `andes` group (check with `id`). The calibration tree is `/raid2/andes/SPECULA_calib`, and the run directory `/home/frossi/andes_run` is open to that group.
- A Python environment with SPECULA's dependencies and CuPy. The tested environment `/home/frossi/.conda/envs/base14` is readable by everyone and can be used as is (below). The branch is put first on `PYTHONPATH`, so the SPECULA installed in that environment is not used.

## 1. Check out the branch

```bash
mkdir -p ~/andes_lift && cd ~/andes_lift
git clone -b andes-fpcf-e2e https://github.com/FabioRossiArcetri/SPECULA.git specula_fpcf
```

## 2. Make a run directory with copies of the LIFT configurations

```bash
SRC=/home/frossi/andes_run
RUN=~/andes_lift/run
mkdir -p $RUN/fpcf $RUN/logs && cd $RUN
ln -s $SRC/calib_fpcf calib_fpcf      # main.root_dir of the defocus runs (read only)
ln -s $SRC/calib_plate calib_plate    # main.root_dir of the plate runs: the same plus the plates (read only)
for n in $(tr -s ' ' '\n' < $SRC/fpcf/runs_ron1.txt | grep -E '^(cl_lift|cl_liftt|fpcf_open|fpcf_hold)'); do
  cp $SRC/fpcf/$n.yml fpcf/
done
ls fpcf | wc -l                       # 76 configurations
```

All paths inside the configurations are relative to the run directory:
- `main.root_dir`: `./calib_fpcf` or `./calib_plate`;
- `plate_file`: `calib_plate/layers/...`;
- `store_dir`: `./output/<name>/`.

So the copies write only under `$RUN`.

## 3. Run

A helper that starts one configuration in the background on a given GPU:

```bash
cat > ~/andes_lift/run1.sh << 'EOF'
#!/bin/bash
# usage: bash ~/andes_lift/run1.sh <name> <gpu> [--overrides "<yaml>"]   (runs fpcf/<name>.yml, log in logs/<name>.log)
ENV=/home/frossi/.conda/envs/base14
CODE=~/andes_lift/specula_fpcf
cd ~/andes_lift/run || exit 1
export PYTHONPATH=$CODE:$CODE/tools/andes/fpcf_e2e_run
export SPECULA_CPU=0 CUDA_VISIBLE_DEVICES=$2
export LD_LIBRARY_PATH="$(ls -d $ENV/lib/python*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH"
N=$1; shift 2
setsid nohup $ENV/bin/python $CODE/tools/andes/fpcf_e2e_run/run_specula.py fpcf/$N.yml "$@" > logs/$N.log 2>&1 < /dev/null &
echo "started $N, pid $!"
EOF
bash ~/andes_lift/run1.sh cl_lift_ej1 0
```

To make a quick check that everything loads, append `--overrides "{main.total_time: 0.5}"`.

Before starting, check `nvidia-smi`: sauron has 2 GPUs of 72 GB and is shared. One run needs about 4 GB of GPU memory. A 30 s run takes about 1 h when 16 runs share the machine.

Results go to `output/<name>/<timestamp>/`:

| file | content |
| --- | --- |
| `srRes.fits` | Strehl ratio |
| `ma.fits` | residual modes, pistons first |
| `dist.fits` | injected petal disturbance |
| `est1.fits`, `est2.fits` | LIFT estimates at 1150 and 1255 nm |
| `unw.fits`, `unwU.fits` | unwrapped pistons |
| `params.yml` | the full configuration |

## The LIFT cases

**Common set-up.** These hold for every case unless stated:
- the full ANDES chain: seeing 0.65", turbulence seed 2, M1/M2 disturbances, the MMSE pyramid loop;
- the petal loop uses two LIFT channels on Shack–Hartmann-like images at 1150 and 1255 nm, 4 mas pixels, 100 ms exposures;
- each petal camera has 1 e⁻ read noise and its own seeds (photon 2 and readout 12 at 1150 nm; photon 3 and readout 13 at 1255 nm). The LIFT estimators are told `ron: 1.0`;
- NGS magnitude 8;
- diversity is defocus: `ref_zern_amp` focus 1.8 and 1.65 rad, i.e. 330 nm;
- the controller is the ANDES `PhaseUnwrapper` + integrators.

**Diversity.** The suffix of the configuration name selects it:
- no suffix: defocus, `Lift`, root `calib_fpcf`;
- `_plate`: the even-Zernike phase plate, `LiftPlate`, root `calib_plate`;
- `_smooth`: the smooth free-form phase plate, `LiftPlate`, root `calib_plate`. This is the recommended plate.

| configurations | what |
| --- | --- |
| `cl_lift_ej{1,2,5}[_plate,_smooth]` | Closed-loop ejections: every 1 s, 1, 2 or 5 random petals jump to new pistons uniform in ±3.4 µm (seeds 1, 2, 3). 30 s, 30 events. Analysis: `analyze_eject.py` |
| `cl_lift_ej{1,2,5}_m<mag>_t<T>[_p5]_smooth` | The same with the smooth plate at NGS magnitude 8–17 and LIFT exposure T = 50–500 ms; `_p5`: one event every 5 s |
| `cl_liftt_ej{1,2,5}` | The ejection runs with the `PetalController` in place of the ANDES unwrapper + integrators |
| `cl_lift_sq30[_plate]`, `cl_lift_s065m8` | Closed loop with the configuration's 1600 nm square wave on petal 0 at 1 Hz (30 s and 10 s) |
| `cl_lift_rnd*[_plate]` | Closed loop, 20 s, all 5 petals jump to random pistons every 1 s (`calib_fpcf/time_hist/fpcf_rnd_<tag>.fits`); `rnd20c`, `rnd3n`, `rnd3t`, `rnd3s*` use the `PetalController` |
| `fpcf_open_m{8,14,17}[_plate,_smooth]` | Petal loop open; random pistons injected on the LIFT branch only, new ones every 100 ms exposure: open-loop LIFT accuracy against the truth. Analysis: `analyze_truth.py` |
| `fpcf_hold_m{8,14,16,17}[_plate]` | The same, with each piston set held for 1 s (10 exposures), for co-adding frames offline |

## Analysis

Run the scripts from the run directory; they read `output/...`:

```bash
cd ~/andes_lift/run
ENV=/home/frossi/.conda/envs/base14
P=~/andes_lift/specula_fpcf/tools/andes/fpcf_e2e_run/fpcf
$ENV/bin/python $P/analyze_eject.py                # cl_{lift,fpcf}_ej{1,2,5}: events recovered or lost, residual
$ENV/bin/python $P/analyze_eject.py _m14_t500      # the same for the _m14_t500 runs (plain, _plate, _smooth)
$ENV/bin/python $P/analyze_closed.py rnd20 lift    # cl_lift_rnd20
$ENV/bin/python $P/analyze_truth.py m8             # fpcf_open_m8: LIFT estimates vs truth
```

`analyze_eject.py` also lists the closed-form (`cl_fpcf_*`) variants; it skips those without output. `analyze_truth.py` writes `fpcf/truth_<tag>.npz` in the run directory.

## Regenerating configurations

The `make_*.py` scripts in `fpcf/` regenerate configurations and histories. They are written to run from `/home/frossi/andes_run`, and they write configurations without read noise: run `patch_ron.py` on what they produce.

To make a new variant, copy one of the configurations and edit it. That is simpler than either script.
