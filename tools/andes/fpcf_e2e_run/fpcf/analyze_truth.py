"""Truth and LIFT errors in an fpcf_open run: python fpcf/analyze_truth.py <tag>

Truth per 100 ms LIFT exposure k (steps 50k..50k+49): mean of the residual modal analysis (fpcf_modes_400:
5 pistons, 5 Zernikes, 10 petal tip-tilts, nm) + the injected pistons (LIFT branch only).
"""
import glob, sys
import numpy as np
from astropy.io import fits
sys.path.insert(0, 'fpcf')
import fpcf_lib as F

tag = sys.argv[1] if len(sys.argv) > 1 else 'm8'
d = sorted(glob.glob(f'output/fpcf_open_{tag}/*/'))[-1]
g = lambda n: fits.getdata(d + n + '.fits').astype(float)
ma, inj = g('ma'), g('inj')
K = len(g('lift1'))
E = 50
mak = ma[:K * E].reshape(K, E, 20)
true_p = mak[:, :, :5].mean(1) + inj[:K * E:E, :5]
lo_mean = mak[:, :, 5:].mean(1)
lo_jit = mak[:, :, 5:].std(1)
names = ['tip', 'tilt', 'focus', 'ast0', 'ast45'] + [f'ptt{k}' for k in range(10)]
sk = slice(3, K)                                          # skip the first 0.3 s (loop transient)
print(f'run {d}: {K} exposures; analysis on {K-3}')
print('residual pistons from the AO loop (mean over exposure), rms over exposures per petal (nm):',
      np.round(mak[sk, :, :5].mean(1).std(0), 1), ' mean:', np.round(mak[sk, :, :5].mean(1).mean(0), 1))
print('within-exposure piston jitter rms (nm):', np.round(np.sqrt((mak[sk, :, :5].std(1) ** 2).mean(0)), 1))
print(f'{"mode":6s} {"mean":>8s} {"rms of exp. mean":>17s} {"jitter in exp.":>15s}  (nm)')
for m in range(15):
    print(f'{names[m]:6s} {lo_mean[sk, m].mean():8.1f} {lo_mean[sk, m].std():17.1f} '
          f'{np.sqrt((lo_jit[sk, m] ** 2).mean()):15.1f}')
tot_mean = np.sqrt((lo_mean[sk] ** 2).sum(1).mean())
tot_jit = np.sqrt((lo_jit[sk] ** 2).sum(1).mean())
print(f'total low order (15 modes): exposure mean {tot_mean:.1f} nm rms, jitter within exposure {tot_jit:.1f} nm rms')
print('SR K (mean after 0.3 s):', g('srRes')[150:].mean().round(3))

# LIFT errors, wrapped per channel
for ch, lam in ((1, 1150.0), (2, 1255.0)):
    L = g(f'lift{ch}')
    for sgn in (1, -1):
        e = F.wrap(2 * np.pi * (sgn * L - true_p) / lam) * lam / (2 * np.pi)
        r = np.sqrt((e[sk] ** 2).mean(1))
        print(f'LIFT ch{ch} sign {sgn:+d}: wrapped error rms {np.sqrt(np.mean(r**2)):.1f} nm, median {np.median(r):.1f}, '
              f'>{lam/20:.0f} nm (lambda/20): {np.mean(r>lam/20)*100:.1f}%')
np.savez(f'fpcf/truth_{tag}.npz', true_p=true_p, lo_mean=lo_mean, lo_jit=lo_jit, K=K)
