# ANDES dual-LIFT petal loop: end-to-end runs with LIFT and with the closed form

This folder has everything needed, on top of SPECULA, to rerun the ANDES petal-sensing end-to-end simulations on sauron. Each case is run twice:
- with **LIFT**;
- with the **closed-form estimator (FPCF)**, on the same chain, seeds and disturbances.

| file | what |
| --- | --- |
| `fpcf_e2e/` | SPECULA plugin package with `LiftPlate`: LIFT with a phase plate as diversity instead of defocus |
| `fpcf/` | the closed-form library `fpcf_lib.py` and the scripts that generated, calibrated and analysed the runs |
| `run_specula.py` | launcher (`specula_main`) |
| `requirements_sauron.txt` | the Python packages, pinned to the versions of the environment used for the reference runs |
| `env.sh` | sets `PYTHONPATH` (this checkout first) and `LD_LIBRARY_PATH` (CUDA 12 libraries) |
| `setup_run.sh` | builds your run directory by copying the configurations and the run-specific data |
| `run1.sh`, `queue.sh` | start one run or a queue of runs on the two GPUs |

The SPECULA objects used by the runs are in this branch (`andes-fpcf-e2e`):
- `Lift`, `PhaseUnwrapper`;
- `FpcfEstimator`, the closed form inside the simulation;
- `PetalController`, the fringe-protected controller;
- the read noise of the petal cameras.

## 0. Requirements

**Account.** You need an account on sauron in the `andes` group (check with `id`). That group can read:
- the shared ANDES calibration tree `/raid2/andes/SPECULA_calib`, used in place;
- the reference run directory `/home/frossi/andes_run`, from which `setup_run.sh` copies.

**Disk.** About 0.5 GB for the copied data, plus the outputs: about 2 MB per closed-loop run, about 60 MB per open-loop run and about 130 MB per hold run (the last two store the LIFT images).

**GPU.** sauron has 2 GPUs of 72 GB and is shared, so check `nvidia-smi` before starting. One run needs about 8 GB of GPU memory; a run started without room fails at once with a CuPy OutOfMemoryError. A 30 s closed-loop run takes about 1 h when 16 runs share the machine.

## 1. Check out the branch

```bash
mkdir -p ~/andes_fpcf && cd ~/andes_fpcf
git clone -b andes-fpcf-e2e https://github.com/FabioRossiArcetri/SPECULA.git specula_fpcf
E2E=~/andes_fpcf/specula_fpcf/tools/andes/fpcf_e2e_run
```

## 2. Python environment

The reference runs used Python 3.14.6 with the packages in `requirements_sauron.txt`. The main ones are numpy 2.5.3, scipy 1.17.1, astropy 7.2.0 and CuPy 14.1.1 for CUDA 12 (cupy-cuda12x), plus the pip CUDA 12 libraries. Torch is not needed.

SPECULA is not installed into the environment. `env.sh` puts this checkout first on `PYTHONPATH`, so any SPECULA already installed in your environment is shadowed and left untouched.

**New environment (recommended):**

```bash
conda create -n specula-andes python=3.14 -y
conda activate specula-andes
pip install -r $E2E/requirements_sauron.txt
```

**Or update an existing environment.** It must be Python 3.14, since the pinned versions are built for it; with an older Python, create the new environment above. Installing pins the listed packages to the reference versions and may up- or downgrade some of them:

```bash
conda activate <your-env>
python --version
pip install -r $E2E/requirements_sauron.txt
```

**Check** (on a GPU node with a free GPU):

```bash
source $E2E/env.sh
CUDA_VISIBLE_DEVICES=1 python -c "import cupy, specula, fpcf_e2e, fpcf_lib; print(cupy.arange(3).sum(), specula.__file__)"
```

The printed path must be in your checkout.

## 3. Make your run directory

```bash
bash $E2E/setup_run.sh ~/andes_fpcf/run
```

This copies three things into `~/andes_fpcf/run`. Nothing in the run directory points into `/home/frossi`, and the script reports any link left there (it should be 0).
- `fpcf/*.yml`: all configurations.
- `fpcf/models*.pkl` and `fpcf/*.npy`: the closed-form constants and the evaluation inputs.
- `calib_fpcf/` and `calib_plate/`: the SPECULA calibration roots. The files made for these runs are copied: piston time histories, the FPCF mode basis and the phase plates. Every other entry is a link to `/raid2/andes/SPECULA_calib`.

Paths inside the configurations are relative to the run directory:
- `main.root_dir`: `./calib_fpcf` or `./calib_plate`;
- `model_file`: `fpcf/models*.pkl`;
- `plate_file`: `calib_plate/layers/...`;
- `store_dir`: `./output/<name>/`.

So always start runs from the run directory.

`fpcf/runs_ron1.txt` lists the 127 runs of the current reference set (LIFT and closed form). These configurations have 1 e⁻ read noise on both petal cameras, as described below. The other ymls in `fpcf/` are earlier or auxiliary configurations:
- `cl_open_*`: closed AO loop with the petal loop open, as the reference for `analyze_closed.py`;
- `fpcf_calib*`: the calibration runs;
- `fpcf_rescal_s3`, `fpcf_ttgrid`, `cl_*_sq10c`: early tests.

## 4. Run

Every session, from the run directory:

```bash
conda activate specula-andes
cd ~/andes_fpcf/run
E2E=~/andes_fpcf/specula_fpcf/tools/andes/fpcf_e2e_run
```

To start runs:

```bash
bash $E2E/run1.sh cl_lift_ej1 0 --overrides "{main.total_time: 0.5}"   # quick check, then without the override
bash $E2E/run1.sh cl_fpcf_ej1 1
bash $E2E/queue.sh 4 cl_lift_ej1_smooth cl_fpcf_ej1_smooth cl_lift_ej2_smooth cl_fpcf_ej2_smooth   # at most 4 at once
```

Logs go to `logs/<name>.log`, results to `output/<name>/<timestamp>/`:

| file | content |
| --- | --- |
| `params.yml` | the full configuration |
| `srRes.fits` | Strehl ratio |
| `ma.fits` | residual modes, pistons first |
| `dist.fits` | injected petal disturbance |
| `est1.fits`, `est2.fits` | piston estimates at 1150 and 1255 nm |
| `unw*.fits` | unwrapped pistons |

The open-loop runs also store the LIFT images, `lift1` and `lift2`.

## 5. The cases

**Common set-up.** These hold for every case unless stated:
- the full ANDES chain: seeing 0.65", turbulence seed 2, M1/M2 disturbances, the MMSE pyramid loop;
- the petal sensor is two LIFT channels (Shack–Hartmann-like images at 1150 and 1255 nm, 4 mas pixels, 100 ms exposures);
- each petal camera has 1 e⁻ read noise and its own seeds (photon 2 and readout 12 at 1150 nm; photon 3 and readout 13 at 1255 nm). The estimators are told `ron: 1.0`;
- NGS magnitude 8;
- the controller is the ANDES `PhaseUnwrapper` plus integrators, once per exposure.

**Estimator.** The second part of the name selects it:
- `cl_lift_*`: SPECULA `Lift` (or `LiftPlate`), pistons plus 5 Zernikes;
- `cl_fpcf_*`: `FpcfEstimator`, the closed form, pistons only.

The closed form uses the two-pass reweighted linear step, the eigenvector and 5 Gauss–Newton steps:
- weights from photon and read noise, with the flux fitted;
- constants `fpcf/models*.pkl` fitted on noise-free calibration runs of the same chain (see §7).

The two estimators see identical images.

**Diversity.** The suffix selects it:
- no suffix: defocus (330 nm); `Lift`; `models.pkl`; root `calib_fpcf`;
- `_smooth`: the smooth free-form phase plate, the recommended one; `LiftPlate`; `models_smooth.pkl`; root `calib_plate`;
- `_plate`: the even-Zernike phase plate. It has been superseded by `_smooth`, and its runs are kept for reference. `LiftPlate`; `models_plate.pkl`; root `calib_plate`.

| configurations (`<e>` = `lift` or `fpcf`) | what |
| --- | --- |
| `cl_<e>_ej{1,2,5}[_plate,_smooth]` | Closed-loop ejections: every 1 s, 1, 2 or 5 random petals jump to pistons uniform in ±3.4 µm (seeds 1, 2, 3). 30 s, 30 events |
| `cl_<e>_ej{1,2,5}_m<mag>_t<T>[_p5]_smooth` | The same with the smooth plate at NGS magnitude 8–17 (it also drives the pyramid) and LIFT exposure T = 50–500 ms; `_p5`: one event every 5 s |
| `cl_liftt_ej{1,2,5}` | LIFT with the `PetalController` instead of the ANDES unwrapper and integrators |
| `cl_<e>_sq30[_plate]`, `cl_<e>_s065m8` | Closed loop with the 1600 nm square wave on petal 0 at 1 Hz (30 s and 10 s) |
| `cl_<e>_rnd*[_plate]` | Closed loop, 20 s: all 5 petals jump to random pistons every 1 s. `rnd20c`, `rnd3n`, `rnd3t`, `rnd3s*` use the `PetalController` |
| `fpcf_open_m{8,14,17}[_plate,_smooth]` | Petal loop open; random pistons injected on the LIFT branch only, new every 100 ms exposure. LIFT runs inside the simulation; the closed form is applied offline to the stored images (§6) |
| `fpcf_hold_m{8,14,16,17}[_plate]` | The same, each piston set held for 1 s (10 exposures), to co-add frames offline into longer exposures (§6) |

## 6. Analysis

Run the scripts from the run directory with `env.sh` sourced. They read `output/...` and `fpcf/...`, and write their results into `fpcf/`.

```bash
source $E2E/env.sh
S=$E2E/fpcf

# closed loop
python $S/analyze_eject.py                 # cl_{lift,liftt,fpcf}_ej{1,2,5}[_plate,_smooth]: events recovered or lost, residuals
python $S/analyze_eject.py _m14_t500       # the same for the _m14_t500 runs
python $S/analyze_closed.py rnd20 open lift fpcf   # cl_{open,lift,fpcf}_rnd20 (cl_open_*: run them too, as reference)

# open loop: LIFT (inside SPECULA) and the closed form (offline) on the same images, against the truth
for t in m8 m14 m17; do for s in "" _plate _smooth; do python $S/analyze_truth.py $t$s; done; done   # truth first
for t in m8 m14 m17; do
  python $S/eval_open.py $t 3 1      # defocus: closed-form variants vs LIFT
  python $S/eval_smooth.py $t        # defocus vs smooth plate, LIFT and closed form
  python $S/eval_plate.py $t         # defocus vs even-Zernike plate
done
python $S/hybrid.py m8               # closed form for the pistons, LIFT for the low orders

# co-added exposures (hold runs): LIFT re-run offline on the GPU, closed form with M reads of read noise
python $S/eval_integ.py fpcf_hold_m16 0
python $S/eval_integ.py fpcf_hold_m16_plate 1
python $S/eval_integ.py summary
```

## 7. Calibration of the closed form (optional)

The constants in `fpcf/models*.pkl` are the ones used for the reference runs. To rebuild them:
1. Run the noise-free calibration configurations `fpcf_calib`, `fpcf_calib_plate` and `fpcf_calib_smooth`. They command pistons and nuisance modes through the LIFT branch.
2. Fit the constants with `python $S/fit_calib.py`, `fit_calib_plate.py` or `fit_calib_smooth.py`.

Back up the copied pickles first.

## 8. Making new configurations

Copy one configuration and edit it; that is the simplest way. The `make_*.py` generators in `fpcf/` also work: run them from the run directory.

Two caveats with the generators:
- they write configurations **without** read noise, so run `python $S/patch_ron.py name1 name2 ...` on what they produce;
- `make_runs.py` and `make_modes.py` read `/raid2/andes/SPECULA_calib` directly.

The `*.sh` files in `fpcf/` are the reference queue scripts; they contain the reference paths. Use `run1.sh` and `queue.sh` above instead.
