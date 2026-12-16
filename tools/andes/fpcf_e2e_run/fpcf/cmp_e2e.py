"""Old (data weights + LM) vs new (two-pass, model code) SPECULA closed form on the archived noise-free open-loop
frames: python fpcf/cmp_e2e.py   (from ~/andes_run; uses output_noron/ and fpcf/results_noron/)"""
import glob, sys, pickle, time
import numpy as np
from astropy.io import fits
sys.path.insert(0, 'fpcf')
import fpcf_lib as F
import fpcf_lib_orig as F0

L = {1: 1150.0, 2: 1255.0}
for tag in ('m8', 'm14'):
    for div, run, mod, tr in (('defocus', f'fpcf_open_{tag}', 'models.pkl', f'truth_{tag}.npz'),
                              ('smooth', f'fpcf_open_{tag}_smooth', 'models_smooth.pkl', f'truth_{tag}_smooth.npz')):
        d = sorted(glob.glob(f'output_noron/{run}/*/'))[-1]
        t = np.load('fpcf/results_noron/' + tr)
        true_p, K = t['true_p'], int(t['K'])
        sk = np.arange(3, K)
        models = pickle.load(open('fpcf/' + mod, 'rb'))
        est = {}
        for ch in (1, 2):
            r0, c0 = models[ch]['window']
            cube = fits.getdata(d + f'det{ch}.fits').astype(float)
            imgs = cube[:, r0:r0 + 20, c0:c0 + 20].reshape(len(cube), 400)
            for nm, lib in (('old', F0), ('new', F)):
                t0 = time.time()
                est[(nm, ch)] = np.array([lib.fpcf(models[ch]['m0'], imgs[k], 0.0)[0][:5] for k in range(K)]) * L[ch] / (2 * np.pi)
                est[('ms', nm, ch)] = (time.time() - t0) / K * 1e3
        LAM = L[1] * L[2] / (L[2] - L[1])
        line = f'{tag:4s} {div:8s}'
        for nm in ('old', 'new'):
            e = {ch: F.wrap(2 * np.pi * (est[(nm, ch)][sk] - true_p[sk]) / L[ch]) * L[ch] / (2 * np.pi) for ch in (1, 2)}
            u = np.array([[F.unwrap2(est[(nm, 1)][k, j], est[(nm, 2)][k, j], L[1], L[2], LAM / 2) for j in range(5)] for k in sk]) - true_p[sk]
            wrong = (np.abs(u) > 300).any(1)
            dmax = np.abs(F.wrap(2 * np.pi * (est[('old', 1)][sk] - est[('new', 1)][sk]) / L[1])).max() * L[1] / (2 * np.pi)
            line += (f' | {nm}: {np.sqrt((e[1]**2).mean()):6.1f}/{np.sqrt((e[2]**2).mean()):6.1f} nm, 2ch '
                     f'{np.sqrt((u[~wrong]**2).mean()):5.1f} nm, wrong {100*wrong.mean():4.1f}%, {est[("ms", nm, 1)]:.1f} ms')
        print(line + f' | max |old-new| ch1 {dmax:.0f} nm', flush=True)
