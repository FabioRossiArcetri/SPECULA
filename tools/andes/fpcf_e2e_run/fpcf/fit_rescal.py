"""Residual-averaged FPCF constants from the fpcf_rescal run: python fpcf/fit_rescal.py <seed>

Each 2 ms frame has known pistons (injected + the loop's own residual pistons) and known low orders (modal
analysis). Ordinary least squares of the frames on the model regressors returns the EXPECTED image under the
AO residual, i.e. the constants for long exposures:
  R0: [1, z]                                   pistons only (31 regressors)
  R1: [1, z] x [1, c_k]           k in LO      + first order in the low orders
  R2: R1 + [1, z] x [c_k c_k']    k,k' in TT   + second order in tip-tilt
LO = tip, tilt, focus, astig x2 (the petal tip-tilts are below 7 nm in ANDES and are left in the average).
"""
import glob, sys, pickle, itertools
import numpy as np
from astropy.io import fits
sys.path.insert(0, 'fpcf')
import fpcf_lib as F

seed = sys.argv[1] if len(sys.argv) > 1 else '3'
d = sorted(glob.glob(f'output/fpcf_rescal_s{seed}/*/'))[-1]
models = pickle.load(open('fpcf/models.pkl', 'rb'))
ma = fits.getdata(d + 'ma.fits').astype(float)
inj = fits.getdata(d + 'inj.fits').astype(float)
n = len(ma)
skip = 150                                                    # loop transient
pist = np.hstack([ma[:, :5] + inj[:, :5], np.zeros((n, 1))])
LO = [0, 1, 2, 3, 4]                                          # indices in ma[:, 5:]
TT = [0, 1]
c_all = ma[:, 5:]
print(f'{d}: {n} frames; LO rms per mode (nm):', np.round(c_all[skip:, :5].std(0), 1),
      'mean:', np.round(c_all[skip:, :5].mean(0), 1))
out = {}
for ch, lam in ((1, 1150.0), (2, 1255.0)):
    r0, c0 = models[ch]['window']
    cube = fits.open(d + f'det{ch}.fits', memmap=True)[0].data
    S = np.asarray(cube[:, r0:r0 + 20, c0:c0 + 20], float).reshape(n, 400)
    tr = np.arange(skip, n - 1000); te = np.arange(n - 1000, n)
    th = 2 * np.pi * pist / lam
    Z1 = np.hstack([np.ones((n, 1)), F.features(th, F.pair_list(6))])     # (n, 31)
    c = c_all[:, LO]
    regs = {'R0': Z1,
            'R1': np.hstack([Z1] + [Z1 * c[:, [k]] for k in range(len(LO))]),
            'R2': np.hstack([Z1] + [Z1 * c[:, [k]] for k in range(len(LO))] +
                            [Z1 * (c[:, [a]] * c[:, [b]]) for a, b in itertools.combinations_with_replacement(TT, 2)])}
    out[ch] = {'window': (r0, c0)}
    for name, X in regs.items():
        coef, *_ = np.linalg.lstsq(X[tr], S[tr], rcond=None)
        pred = X[te] @ coef
        err = np.linalg.norm(pred - S[te], axis=1) / np.linalg.norm(S[te], axis=1)
        # model accuracy for the MEAN image: average residual over 50-frame blocks (like 100 ms)
        blk = (pred - S[te]).reshape(20, 50, 400).mean(1)
        ref = S[te].reshape(20, 50, 400).mean(1)
        errb = np.linalg.norm(blk, axis=1) / np.linalg.norm(ref, axis=1)
        print(f'ch{ch} {name}: {X.shape[1]} regressors; hold-out error per 2 ms frame {err.mean():.3f}, '
              f'per 50-frame mean {errb.mean():.3f}')
        m = F.FPCFModel(lam, 6, 5, coef[0], coef[1:31].T)
        if name != 'R0':
            M = len(LO)
            m.M = M
            m.G = np.array([coef[31 * (k + 1)] for k in range(M)]).T
            m.V = np.array([coef[31 * (k + 1) + 1:31 * (k + 2)].T for k in range(M)])
            m.H = np.zeros((400, M, M)); m.U = np.zeros((M, M, 400, 30))
            if name == 'R2':
                base = 31 * (M + 1)
                for i, (a, b) in enumerate(itertools.combinations_with_replacement(TT, 2)):
                    k = coef[base + 31 * i]; u = coef[base + 31 * i + 1:base + 31 * (i + 1)].T
                    if a == b:
                        m.H[:, a, a] = 2 * k; m.U[a, a] = 2 * u
                    else:
                        m.H[:, a, b] = m.H[:, b, a] = k; m.U[a, b] = m.U[b, a] = u
        out[ch][name] = m
        if name in ('R0', 'R1'):
            # speckle covariance of a 100 ms (50-frame) mean, relative to the window flux squared
            rr = (S[tr] - X[tr] @ coef) / S[tr].sum(1, keepdims=True)
            Cf = rr.T @ rr / len(rr)
            nb = len(rr) // 50
            rb = rr[:nb * 50].reshape(nb, 50, 400).mean(1)
            kappa = (rb ** 2).sum(1).mean() / np.trace(Cf)
            C = kappa * Cf
            C += 1e-3 * np.trace(C) / 400 * np.eye(400)
            out[ch][name + '_cov'] = C
            print(f'   speckle covariance: 100 ms / 2 ms variance ratio {kappa:.3f} '
                  f'(1/50 = 0.020 if independent); rms relative speckle per pixel {np.sqrt(np.trace(C)/400):.2e}')
    out[ch]['lo_mean'] = c_all[skip:, LO].mean(0); out[ch]['lo_std'] = c_all[skip:, LO].std(0)
pickle.dump(out, open(f'fpcf/models_rescal_s{seed}.pkl', 'wb'))
print('saved')
