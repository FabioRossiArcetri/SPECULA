"""Hybrid estimator: FPCF closed form for the pistons, LIFT for the low orders (same images, open runs).
python fpcf/hybrid.py <tag>
1. LIFT's Zernike estimates (liftz1/2: tip, tilt, focus, astig x2, nm) against the true exposure means.
2. FPCF pistons with the constants at LIFT's tip-tilt (exact translation grid model).
3. FPCF pistons with the clean 2nd-order model evaluated at LIFT's 5 low orders (pistons-only fit at fixed c).
Compared with FPCF pistons only, the oracle (true tip-tilt) and LIFT itself; same single-shot unwrap.
"""
import glob, sys, pickle
import numpy as np
from astropy.io import fits
sys.path.insert(0, 'fpcf')
import fpcf_lib as F

tag = sys.argv[1] if len(sys.argv) > 1 else 'm8'
d = sorted(glob.glob(f'output/fpcf_open_{tag}/*/'))[-1]
tr = np.load(f'fpcf/truth_{tag}.npz'); tp, lo, K = tr['true_p'], tr['lo_mean'], int(tr['K'])
clean = pickle.load(open('fpcf/models.pkl', 'rb')); ttm = pickle.load(open('fpcf/models_tt.pkl', 'rb'))
L = {1: 1150.0, 2: 1255.0}; LAM = L[1] * L[2] / (L[2] - L[1])
sk = np.arange(3, K)
RON2 = 1.0  # read noise 1 e- rms (ron1 runs)
names = ['tip', 'tilt', 'focus', 'ast0', 'ast45']
V = ['LIFT', 'FPCF pistons only', 'hybrid: FPCF + LIFT tip-tilt (exact TT model)',
     'hybrid: FPCF + LIFT 5 low orders (2nd-order model)', 'oracle: FPCF + true tip-tilt',
     'hybrid: FPCF + LIFT 1150 nm tip-tilt in both channels']
z1 = fits.getdata(d + 'liftz1.fits').astype(float)
est = {}


def at_fixed_c(m, c):
    b, W = m.bW(c)
    return F.FPCFModel(m.lam, m.N, m.ref, b, W)


for ch in (1, 2):
    z = fits.getdata(d + f'liftz{ch}.fits').astype(float)
    print(f'ch{ch}: LIFT low orders vs true exposure means (nm), sign +1 (LIFT Zernike convention; its pistons are -1)')
    for m in range(5):
        c = np.corrcoef(z[sk, m], lo[sk, m])[0, 1]
        e = z[sk, m] - lo[sk, m]
        print(f'   {names[m]:6s} corr {c:+.2f}  rms truth {lo[sk, m].std():5.1f}  rms LIFT {z[sk, m].std():5.1f}  '
              f'rms error {np.sqrt(np.mean(e**2)):5.1f}  mean error {e.mean():+5.1f}')
    lz = z
    r0, c0 = clean[ch]['window']
    cube = fits.getdata(d + f'det{ch}.fits').astype(float)
    S = cube[:, r0:r0 + 20, c0:c0 + 20].reshape(len(cube), 400)
    g = ttm[ch]['tt']; m2 = clean[ch]['m2']
    out = {v: [] for v in V[1:]}
    for k in range(K):
        s = S[k]
        c15 = np.zeros(15); c15[:5] = lz[k]
        out[V[1]].append(F.fpcf(clean[ch]['m0'], s, RON2)[0][:5])
        out[V[2]].append(F.fpcf(g.at(*lz[k, :2]), s, RON2)[0][:5])
        out[V[3]].append(F.fpcf(at_fixed_c(m2, c15), s, RON2)[0][:5])
        out[V[4]].append(F.fpcf(g.at(*lo[k, :2]), s, RON2)[0][:5])
        out[V[5]].append(F.fpcf(g.at(*z1[k, :2]), s, RON2)[0][:5])
    for v, x in out.items():
        est[(v, ch)] = np.array(x) * L[ch] / (2 * np.pi)
    est[('LIFT', ch)] = -fits.getdata(d + f'lift{ch}.fits').astype(float)

wr = lambda e, lam: F.wrap(2 * np.pi * e / lam) * lam / (2 * np.pi)
print(f'\n{"estimator":52s} | ch1 rms | ch2 rms | 2-ch rms ok | wrong fringe')
for v in V:
    e1 = wr(est[(v, 1)] - tp, L[1])[sk]; e2 = wr(est[(v, 2)] - tp, L[2])[sk]
    pu = np.array([[F.unwrap2(est[(v, 1)][k, j], est[(v, 2)][k, j], L[1], L[2], LAM / 2) for j in range(5)]
                   for k in range(K)])
    eu = (pu - tp)[sk]; bad = (np.abs(eu) > 300).any(1)
    print(f'{v:52s} | {np.sqrt((e1**2).mean()):7.1f} | {np.sqrt((e2**2).mean()):7.1f} | '
          f'{np.sqrt((eu[~bad]**2).mean()):10.1f} | {bad.mean()*100:6.1f}%')
pickle.dump({'est': est, 'true_p': tp}, open(f'fpcf/hybrid_{tag}.pkl', 'wb'))
