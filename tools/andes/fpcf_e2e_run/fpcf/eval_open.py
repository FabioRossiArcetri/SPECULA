"""FPCF variants vs LIFT on the same 100 ms images of an fpcf_open run: python fpcf/eval_open.py <tag> <rescal seed>

Per channel: wrapped piston error (nm) vs truth (residual modal analysis + injection, see analyze_truth.py).
Two channels: the same single-shot unwrap (fpcf_lib.unwrap2, +-6.87 um) applied to every estimator; also
SPECULA's PhaseUnwrapper output for LIFT (it uses a temporal window).
"""
import glob, sys, pickle, time
import numpy as np
from astropy.io import fits
sys.path.insert(0, 'fpcf')
import fpcf_lib as F

tag = sys.argv[1] if len(sys.argv) > 1 else 'm8'
seed = sys.argv[2] if len(sys.argv) > 2 else '3'
ron = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
d = sorted(glob.glob(f'output/fpcf_open_{tag}/*/'))[-1]
tr = np.load(f'fpcf/truth_{tag}.npz')
true_p, K = tr['true_p'], int(tr['K'])
clean = pickle.load(open('fpcf/models.pkl', 'rb'))
res = pickle.load(open(f'fpcf/models_rescal_s{seed}.pkl', 'rb'))
L = {1: 1150.0, 2: 1255.0}
LAM = L[1] * L[2] / (L[2] - L[1])
sk = np.arange(3, K)
ttm = pickle.load(open('fpcf/models_tt.pkl', 'rb'))
imgs, full = {}, {}
for ch in (1, 2):
    r0, c0 = clean[ch]['window']
    cube = fits.getdata(d + f'det{ch}.fits').astype(float)
    full[ch] = cube
    imgs[ch] = cube[:, r0:r0 + 20, c0:c0 + 20].reshape(len(cube), 400)
print(f'{d}: photons in window per exposure ~{imgs[1][sk].sum(1).mean():.3g} (ch1)')


def run(variant, ch, k):
    s = imgs[ch][k]
    if variant == 'clean, TT fitted on the grid model':
        return F.fpcf_tt_fit(ttm[ch]['tt'], s, ron ** 2, tt_sigma=(res[ch]['lo_std'][0] + 5, res[ch]['lo_std'][1] + 5))
    if variant == 'clean, exact TT (centroid + grid)':
        return F.fpcf_tt(ttm[ch]['tt'], full[ch][k], s, ron ** 2)
    if variant == 'clean, pistons only':
        return F.fpcf(clean[ch]['m0'], s, ron ** 2)
    if variant == 'clean, + 15 modes (2nd order)':
        return F.fpcf(clean[ch]['m2'], s, ron ** 2, modes=True, prior_c=np.full(15, 1 / 30. ** 2))
    if variant == 'residual-avg, pistons only':
        return F.fpcf(res[ch]['R0'], s, ron ** 2)
    if variant == 'residual-avg, + LO (1st order)':
        m = res[ch]['R1']
        return F.fpcf(m, s, ron ** 2, modes=True, prior_c=1 / (res[ch]['lo_std'] ** 2 + res[ch]['lo_mean'] ** 2))
    if variant == 'residual-avg, pistons only, speckle GLS':
        return F.fpcf(res[ch]['R0'], s, ron ** 2, cov_rel=res[ch]['R0_cov'])
    if variant == 'clean, pistons only, speckle GLS':
        return F.fpcf(clean[ch]['m0'], s, ron ** 2, cov_rel=res[ch]['R0_cov'])
    if variant == 'residual-avg, + LO (1st order), speckle GLS':
        m = res[ch]['R1']
        return F.fpcf(m, s, ron ** 2, modes=True, prior_c=1 / (res[ch]['lo_std'] ** 2 + res[ch]['lo_mean'] ** 2),
                      cov_rel=res[ch]['R1_cov'])
    if variant == 'residual-avg, + LO (TT 2nd order)':
        m = res[ch]['R2']
        return F.fpcf(m, s, ron ** 2, modes=True, prior_c=1 / (res[ch]['lo_std'] ** 2 + res[ch]['lo_mean'] ** 2))


ALL = ['clean, pistons only', 'residual-avg, pistons only',
       'residual-avg, + LO (1st order)', 'residual-avg, + LO (TT 2nd order)',
       'clean, pistons only, speckle GLS', 'residual-avg, pistons only, speckle GLS',
       'residual-avg, + LO (1st order), speckle GLS', 'clean, exact TT (centroid + grid)', 'clean, TT fitted on the grid model']
variants = [ALL[int(i)] for i in sys.argv[4].split(',')] if len(sys.argv) > 4 else ALL
est = {}
for v in variants:
    t0 = time.time()
    for ch in (1, 2):
        out = np.array([run(v, ch, k)[0][:5] for k in range(K)]) * L[ch] / (2 * np.pi)
        est[(v, ch)] = out
    est[(v, 'time')] = (time.time() - t0) / (2 * K)
for ch in (1, 2):
    est[('LIFT', ch)] = -fits.getdata(d + f'lift{ch}.fits').astype(float)


def wrapped_err(e, lam):
    return F.wrap(2 * np.pi * e / lam) * lam / (2 * np.pi)


print(f'\n{"estimator":44s} | {"ch1 rms":>8s} {"med":>6s} {">lam/20":>8s} | {"ch2 rms":>8s} {"med":>6s} {">lam/20":>8s} '
      f'| 2-ch unwrap: {"rms ok":>7s} {"wrong fringe":>12s} | ms/img')
summary = {}
for v in ['LIFT'] + variants:
    line = f'{v:44s} |'
    for ch in (1, 2):
        e = wrapped_err(est[(v, ch)] - true_p, L[ch])[sk]
        r = np.sqrt((e ** 2).mean(1))
        line += f' {np.sqrt((e**2).mean()):8.1f} {np.median(r):6.1f} {np.mean(r > L[ch]/20)*100:7.1f}% |'
        summary[(v, ch)] = e
    pu = np.array([[F.unwrap2(est[(v, 1)][k, j], est[(v, 2)][k, j], L[1], L[2], LAM / 2) for j in range(5)]
                   for k in range(K)])
    eu = (pu - true_p)[sk]
    wrong = np.abs(eu) > 300
    ok = ~wrong.any(1)
    line += f'             {np.sqrt((eu[ok]**2).mean()):7.1f} {np.mean(wrong.any(1))*100:11.1f}% |'
    line += f' {est.get((v, "time"), float("nan"))*1e3:6.1f}'
    summary[(v, 'unwrap')] = eu
    print(line)
u = -fits.getdata(d + 'unw.fits').astype(float)
eu = (u - true_p)[sk]
wrong = np.abs(eu) > 300
print(f'{"LIFT + SPECULA PhaseUnwrapper (temporal)":36s} | 2-ch: rms (no wrong fringe) '
      f'{np.sqrt((eu[~wrong.any(1)]**2).mean()):.1f} nm, wrong fringe {np.mean(wrong.any(1))*100:.1f}%')
pickle.dump({'est': est, 'true_p': true_p, 'summary': summary}, open(f'fpcf/eval_{tag}_s{seed}_' + (sys.argv[4].replace(',', '') if len(sys.argv) > 4 else 'all') + '.pkl', 'wb'))
