"""Integration-time test, evaluation (run from ~/andes_run):
    python fpcf/eval_integ.py <run> [gpu]        e.g. fpcf_hold_m16_plate 0   -> fpcf/integ_<run>.npz
    python fpcf/eval_integ.py summary             -> table over all runs

Runs from make_integ_runs.py: pistons held 1 s = frames 10j..10j+9 (100 ms each), sets j = 1..39 (set 0 skipped,
AO transient). For M = 1, 2, 5, 10 the M consecutive frames of a set are summed (each frame carries the 1 e- read
noise of the petal cameras, so the sum has M reads: read-noise variance M e-^2 per pixel, told to both estimators),
giving 10/M exposures per set. On each summed image:
  * the closed form, pistons only, the same constants as in eval_plate.py (models.pkl / models_plate.pkl);
  * SPECULA's LIFT (Lift / LiftPlate, the parameters of the simulation config), offline, sign -1.
Truth of an exposure: mean over its frames of (residual modal-analysis pistons averaged over the frame's 50 steps
+ injected pistons), as in analyze_truth.py. Two-channel single-shot unwrap (fpcf_lib.unwrap2, +-6.87 um) for
both estimators; wrong fringe: error > 300 nm on any petal.
"""
import glob, sys, time, pickle
import numpy as np
from astropy.io import fits
sys.path.insert(0, 'fpcf')
sys.path.insert(0, '.')
import fpcf_lib as F

L = {1: 1150.0, 2: 1255.0}
LAM = L[1] * L[2] / (L[2] - L[1])
MS = (1, 2, 5, 10)
E, SET = 50, 10


def wrapped(e, lam):
    return F.wrap(2 * np.pi * e / lam) * lam / (2 * np.pi)


def evaluate(run, gpu):
    import yaml
    import specula
    specula.init(gpu, precision=1)
    from specula.data_objects.simul_params import SimulParams
    from specula.data_objects.ifunc import IFunc
    from specula.processing_objects.lift import Lift
    from iteras.calib_manager import CalibManager
    from fpcf_e2e.lift_plate import LiftPlate
    d = sorted(glob.glob(f'output/{run}/*/'))[-1]
    cfg = yaml.safe_load(open(f'fpcf/{run}.yml'))
    plate = run.endswith('_plate')
    models = pickle.load(open('fpcf/models_plate.pkl' if plate else 'fpcf/models.pkl', 'rb'))
    ma = fits.getdata(d + 'ma.fits').astype(float)
    inj = fits.getdata(d + 'inj.fits').astype(float)
    cubes = {ch: fits.getdata(d + f'det{ch}.fits') for ch in (1, 2)}
    K = len(cubes[1])
    tf = ma[:K * E].reshape(K, E, 20)[:, :, :5].mean(1) + inj[:K * E:E, :5]       # per-frame truth
    nset = K // SET
    root = cfg['main']['root_dir']
    sp = SimulParams(pixel_pupil=400, pixel_pitch=0.0975, root_dir=root, time_step=0.002, total_time=1.0)
    ifunc = IFunc.restore(CalibManager(root).filename('ifunc', 'ANDES_400pix_all_modes'), target_device_idx=gpu)
    lifts = {}
    for ch in (1, 2):
        c = cfg[f'liftestimator{ch}']
        pars = {k: v for k, v in c.items() if k not in ('class', 'inputs', 'outputs', 'simul_params_ref',
                                                        'ifunc_object', 'gui_pos')}
        Kl = LiftPlate if c['class'] == 'LiftPlate' else Lift
        lifts[ch] = Kl(simul_params=sp, ifunc=ifunc, target_device_idx=gpu, precision=1, **pars)
    out = {}
    t0 = time.time()
    ron = float(cfg['liftestimator1'].get('ron', 0.0))
    for M in MS:
        for ch in (1, 2):
            lifts[ch].ron = ron * M ** 0.5                     # M reads in the co-added image
        groups = [list(range(SET * j + M * i, SET * j + M * (i + 1))) for j in range(1, nset) for i in range(SET // M)]
        truth = np.array([tf[g].mean(0) for g in groups])
        span = np.array([6000.0 if (j % 2) else 500.0 for j in range(1, nset) for i in range(SET // M)])
        est = {}
        for ch in (1, 2):
            r0, c0 = models[ch]['window']
            fp, lf, nph = [], [], []
            for g in groups:
                img = np.asarray(cubes[ch][g], np.float64).sum(0)
                s = img[r0:r0 + 20, c0:c0 + 20].reshape(400)
                nph.append(s.sum())
                fp.append(F.fpcf(models[ch]['m0'], s, M * ron ** 2)[0][:5] * L[ch] / (2 * np.pi))
                _, coeffs, _ = lifts[ch].phaseEstimation(lifts[ch].to_xp(img.astype(np.float32)))
                lf.append(-np.asarray(specula.cpuArray(coeffs[:5]), float))
            est[('FPCF', ch)] = np.array(fp)
            est[('LIFT', ch)] = np.array(lf)
            est[('nph', ch)] = np.array(nph)
        out[M] = {'truth': truth, 'span': span, 'est': est}
        print(f'{run}: M={M} done ({len(groups)} exposures, {time.time()-t0:.0f} s)', flush=True)
    if 1 in out:                                    # consistency: offline LIFT vs LIFT inside the simulation, M=1
        lin = -fits.getdata(d + 'lift1.fits').astype(float)[:K]
        g1 = [SET * j + i for j in range(1, nset) for i in range(SET)]
        dif = wrapped(out[1]['est'][('LIFT', 1)] - lin[g1], L[1])
        print(f'{run}: offline vs in-simulation LIFT (ch1, M=1): rms difference {np.sqrt((dif**2).mean()):.2f} nm')
    pickle.dump(out, open(f'fpcf/integ_{run}.pkl', 'wb'))


def metrics(o):
    res = {}
    for v in ('LIFT', 'FPCF'):
        e = {ch: wrapped(o['est'][(v, ch)] - o['truth'], L[ch]) for ch in (1, 2)}
        pu = np.array([[F.unwrap2(o['est'][(v, 1)][k, j], o['est'][(v, 2)][k, j], L[1], L[2], LAM / 2)
                        for j in range(5)] for k in range(len(o['truth']))])
        eu = pu - o['truth']
        wrong = (np.abs(eu) > 300).any(1)
        res[v] = (np.sqrt((e[1] ** 2).mean()), np.sqrt((e[2] ** 2).mean()),
                  np.sqrt((eu[~wrong] ** 2).mean()) if (~wrong).any() else np.nan, wrong.mean() * 100,
                  wrong[o['span'] < 1000].mean() * 100, wrong[o['span'] > 1000].mean() * 100, len(wrong))
    return res


def summary():
    rows = []
    for mag in (8, 14, 16, 17):
        for div in ('', '_plate'):
            f = f'fpcf/integ_fpcf_hold_m{mag}{div}.pkl'
            try:
                out = pickle.load(open(f, 'rb'))
            except FileNotFoundError:
                print(f'{f}: missing'); continue
            print(f'\nmagnitude {mag}, {"plate" if div else "defocus"}')
            print(f'  {"T":>5s} {"n exp":>5s} {"photons":>9s} | {"estimator":5s} {"ch1 rms":>7s} {"ch2 rms":>7s} '
                  f'{"2ch ok":>7s} {"wrong":>6s} {"small":>6s} {"large":>6s}')
            for M in MS:
                o = out[M]
                r = metrics(o)
                nph = o['est'][('nph', 2)].mean()
                for v in ('LIFT', 'FPCF'):
                    a = r[v]
                    print(f'  {M*100:4d}ms {a[6]:5d} {nph:9.3g} | {v:5s} {a[0]:7.1f} {a[1]:7.1f} {a[2]:7.1f} '
                          f'{a[3]:5.1f}% {a[4]:5.1f}% {a[5]:5.1f}%')
                    rows.append((mag, div or '_defocus', M, v) + tuple(a) + (nph,))
    np.save('fpcf/integ_summary.npy', np.array(rows, dtype=object), allow_pickle=True)


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        summary()
    else:
        evaluate(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
