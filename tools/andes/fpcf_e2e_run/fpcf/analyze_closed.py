"""Closed-loop summary for cl_{open,lift,fpcf}_<tag>: python fpcf/analyze_closed.py <tag> [names...]

K Strehl (psf at 2200 nm) and the petal residual from the modal analysis of the on-axis residual
(5 piston modes + reference petal; rms over the 6 petals after removing their mean), after the petal-loop gate
(0.5 s). Steps of the 1600 nm square disturbance (petal 0, 1 Hz) every 0.5 s: recovery time to |petal rms| <
100 nm, and the fraction of time with a petal error beyond half a wavelength at 1150 nm (a wrong fringe).
"""
import glob, sys
import numpy as np
from astropy.io import fits

tag = sys.argv[1]
names = sys.argv[2:] or ['open', 'lift', 'fpcf']
for name in names:
    ds = sorted(glob.glob(f'output/cl_{name}_{tag}/*/'))
    if not ds:
        print(f'{name:5s}: no output'); continue
    d = ds[-1]
    sr = fits.getdata(d + 'srRes.fits').astype(float)
    ma = fits.getdata(d + 'ma.fits').astype(float)
    t = np.arange(len(sr)) * 0.002
    p6 = np.hstack([ma[:, :5], np.zeros((len(ma), 1))])
    p6 -= p6.mean(1, keepdims=True)
    prms = np.sqrt((p6 ** 2).mean(1))
    pmax = np.abs(p6).max(1)
    g = t >= 0.6
    dist = fits.getdata(d + 'dist.fits').astype(float)
    ch = np.nonzero(np.abs(np.diff(dist[:, :5], axis=0)).max(1) > 1)[0] + 1
    steps = t[ch]
    steps = steps[steps >= 0.4]
    ends = np.r_[steps[1:], t[-1]]
    rec = []
    for ts, te in zip(steps, ends):
        sel = (t >= ts) & (t < te)
        ok = np.nonzero(prms[sel] < 100)[0]
        rec.append(ok[0] * 0.002 if len(ok) else np.nan)
    rec = np.array(rec)
    print(f'{name:5s} ({d}): K SR mean {sr[g].mean():.3f} (median {np.median(sr[g]):.3f}); '
          f'petal rms mean {prms[g].mean():.0f} nm, median {np.median(prms[g]):.0f} nm; '
          f'time with a petal beyond 575 nm: {np.mean(pmax[g] > 575)*100:.1f}%; '
          f'{len(steps)} steps: recovery to <100 nm median {np.nanmedian(rec)*1e3:.0f} ms, never in {np.mean(np.isnan(rec))*100:.0f}%')
    np.savez(f'fpcf/cl_{name}_{tag}.npz', t=t, sr=sr, prms=prms, pmax=pmax, p6=p6)
