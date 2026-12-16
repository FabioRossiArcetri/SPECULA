"""Split the petal residual of a closed-loop run: ma = dist + ctrl + h  (h: everything else, mainly the pyramid/M4).
python fpcf/diag_rnd.py <tag> <names...>"""
import glob, sys
import numpy as np
from astropy.io import fits
tag = sys.argv[1]
for n in sys.argv[2:]:
    d = sorted(glob.glob(f'output/cl_{n}_{tag}/*/'))[-1]
    g = lambda x: fits.getdata(d + x + '.fits').astype(float)
    ma, dist = g('ma')[:, :5], g('dist')[:, :5]
    ctrl_t = fits.getdata(d + 'ctrl.fits', 1); ctrl_v = g('ctrl')
    tt = np.arange(len(ma)) * 2_000_000
    idx = np.clip(np.searchsorted(ctrl_t, tt, side='right') - 1, 0, None)
    ctrl = np.where((np.searchsorted(ctrl_t, tt, side='right') - 1)[:, None] >= 0, ctrl_v[idx], 0.0)
    for sgn in (1, -1):
        h = ma - dist - sgn * ctrl
        print(f'{n} sign {sgn:+d}: rms over time of h (nm) per petal {np.round(np.sqrt((h[300:]**2).mean(0)))}')
    h = ma - dist - ctrl
    for t0 in (1, 3, 5, 8, 12, 16, 19.9):
        k = int(t0 / 0.002)
        print(f'   t={t0:5.1f}s dist {np.round(dist[k])}  ctrl {np.round(ctrl[k])}  ma {np.round(ma[k])}  h {np.round(h[k])}')
