"""Defocus against plate in the full ANDES chain, same exposures (run from ~/andes_run):
    python fpcf/eval_smooth.py <tag>          e.g. m8, m14
Runs: output/fpcf_open_<tag>/ (LIFT defocus, SPECULA Lift) and output/fpcf_open_<tag>_smooth/ (smooth plate,
LiftPlate); same seeds, injection and AO loop. Truth per run from fpcf/truth_<tag>[_smooth].npz (analyze_truth.py).
Estimators as in eval_open.py: FPCF clean constants, pistons only (models.pkl / models_smooth.pkl); SPECULA LIFT
inside the simulation (sign -1); the same single-shot two-channel unwrap (fpcf_lib.unwrap2, +-6.87 um) for both;
SPECULA PhaseUnwrapper on LIFT. Wrong fringe: error > 300 nm on any petal. Bootstrap over exposures (1000).
"""
import glob, sys, pickle, time
import numpy as np
from astropy.io import fits
sys.path.insert(0, 'fpcf')
import fpcf_lib as F

tag = sys.argv[1] if len(sys.argv) > 1 else 'm8'
L = {1: 1150.0, 2: 1255.0}
LAM = L[1] * L[2] / (L[2] - L[1])
rng = np.random.default_rng(0)
NB = 1000
RON = 1.0                                   # petal-camera read noise (e-), as in the configs


def wrapped_err(e, lam):
    return F.wrap(2 * np.pi * e / lam) * lam / (2 * np.pi)


res = {}
for div, run, mod, tr in (('defocus', f'fpcf_open_{tag}', 'models.pkl', f'truth_{tag}.npz'),
                          ('smooth', f'fpcf_open_{tag}_smooth', 'models_smooth.pkl', f'truth_{tag}_smooth.npz')):
    d = sorted(glob.glob(f'output/{run}/*/'))[-1]
    t = np.load('fpcf/' + tr)
    true_p, K = t['true_p'], int(t['K'])
    sk = np.arange(3, K)
    models = pickle.load(open('fpcf/' + mod, 'rb'))
    est = {}
    t0 = time.time()
    for ch in (1, 2):
        r0, c0 = models[ch]['window']
        cube = fits.getdata(d + f'det{ch}.fits').astype(float)
        imgs = cube[:, r0:r0 + 20, c0:c0 + 20].reshape(len(cube), 400)
        est[('FPCF', ch)] = np.array([F.fpcf(models[ch]["m0"], imgs[k], RON ** 2)[0][:5] for k in range(K)]) * L[ch] / (2 * np.pi)
        est[('LIFT', ch)] = -fits.getdata(d + f'lift{ch}.fits').astype(float)[:K]
    tms = (time.time() - t0) / (2 * K) * 1e3
    phot = imgs[sk].sum(1).mean()
    res[div] = {'d': d, 'true_p': true_p, 'sk': sk, 'est': est}
    print(f'\n{div}: {d}, {len(sk)} exposures, photons in the 20x20 window (ch2) {phot:.3g}, FPCF {tms:.1f} ms/image')
    print(f'  {"estimator":10s} | {"ch1 rms":>8s} {"ch2 rms":>8s} | {"2-ch rms ok":>11s} {"wrong fringe":>12s} | ch1-ch2 rms, corr')
    for v in ('LIFT', 'FPCF'):
        e = {ch: wrapped_err(est[(v, ch)] - true_p, L[ch])[sk] for ch in (1, 2)}
        pu = np.array([[F.unwrap2(est[(v, 1)][k, j], est[(v, 2)][k, j], L[1], L[2], LAM / 2) for j in range(5)]
                       for k in range(K)])
        eu = (pu - true_p)[sk]
        wrong = (np.abs(eu) > 300).any(1)
        dif = (e[1] - e[2]).ravel()
        corr = np.corrcoef(e[1].ravel(), e[2].ravel())[0, 1]
        bs = []
        for _ in range(NB):
            i = rng.integers(0, len(sk), len(sk))
            ok = ~wrong[i]
            bs.append([np.sqrt((e[1][i] ** 2).mean()), np.sqrt((e[2][i] ** 2).mean()),
                       np.sqrt((eu[i][ok] ** 2).mean()), wrong[i].mean() * 100])
        bs = np.std(bs, 0)
        vals = [np.sqrt((e[1] ** 2).mean()), np.sqrt((e[2] ** 2).mean()), np.sqrt((eu[~wrong] ** 2).mean()), wrong.mean() * 100]
        res[div][v] = {'vals': vals, 'bs': bs, 'e': e, 'eu': eu, 'wrong': wrong}
        print(f'  {v:10s} | {vals[0]:5.1f}+-{bs[0]:3.1f} {vals[1]:5.1f}+-{bs[1]:3.1f} | {vals[2]:6.1f}+-{bs[2]:3.1f} '
              f'{vals[3]:6.1f}+-{bs[3]:3.1f}% | {np.sqrt((dif**2).mean()):6.1f} nm, {corr:.2f}')
    u = -fits.getdata(d + 'unw.fits').astype(float)[:K]
    eu = (u - true_p)[sk]
    wrong = (np.abs(eu) > 300).any(1)
    res[div]['LIFT+PhaseUnwrapper'] = {'vals': [np.nan, np.nan, np.sqrt((eu[~wrong] ** 2).mean()), wrong.mean() * 100]}
    print(f'  LIFT + SPECULA PhaseUnwrapper: 2-ch rms ok {np.sqrt((eu[~wrong]**2).mean()):.1f} nm, '
          f'wrong fringe {wrong.mean()*100:.1f}%')

a, b = res['defocus'], res['smooth']
if a['true_p'].shape == b['true_p'].shape:
    print(f'\ntruth difference between the two runs: rms {np.sqrt(((a["true_p"] - b["true_p"])[a["sk"]] ** 2).mean()):.2f} nm')
for v in ('LIFT', 'FPCF'):
    wa, wb = a[v]['wrong'], b[v]['wrong']
    print(f'{v}: wrong fringe defocus only {np.sum(wa & ~wb)}, plate only {np.sum(~wa & wb)}, both {np.sum(wa & wb)} '
          f'(of {len(wa)})')
pickle.dump(res, open(f'fpcf/eval_smooth_{tag}.pkl', 'wb'))
print(f'saved fpcf/eval_smooth_{tag}.pkl')
