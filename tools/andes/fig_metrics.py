"""Numbers for the two closed-loop slide captions, from the regenerated stores."""
import glob
import os

import numpy as np
from astropy.io import fits

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def rd(store, name):
    d = sorted(glob.glob(store + '/*'))[-1]
    h = fits.open(os.path.join(d, name))
    return np.asarray(h[0].data, float)


STEP = 2.0
GATE = 50

sr_a = rd('output/fig_tl_atmo', 'srRes.fits').ravel()
sr_p = rd('output/fig_tl_postao', 'srRes.fits').ravel()
mod_p = rd('output/fig_tl_postao', 'resMod.fits')
meas_p = rd('output/fig_tl_postao', 'measPist.fits')

print('=== timeline ===')
print(f'0.8" plateau Strehl (last 20): {sr_a[-20:].mean():.3f} +- {sr_a[-20:].std():.3f}')
print(f'0.0" plateau Strehl (last 20): {sr_p[-20:].mean():.3f}')
eject = 80                                # 160 ms
i_min = eject + int(np.argmin(sr_a[eject:eject + 30]))
print(f'0.8": minimum at step {i_min} ({i_min * STEP:.0f} ms), Strehl {sr_a[i_min]:.3f}')
back = i_min + int(np.argmax(sr_a[i_min:] > 0.58))
print(f'0.8": back above 0.58 at step {back} ({back * STEP:.0f} ms) = {back - i_min} steps')
i_min_p = eject + int(np.argmin(sr_p[eject:eject + 30]))
print(f'0.0": minimum at step {i_min_p} ({i_min_p * STEP:.0f} ms), Strehl {sr_p[i_min_p]:.3f}')
back_p = i_min_p + int(np.argmax(sr_p[i_min_p:] > 0.95))
print(f'0.0": back above 0.95 at step {back_p} = {back_p - i_min_p} steps')
print(f'petal 0: injected {mod_p[eject - 1, 0]:.0f} -> {mod_p[eject + 2, 0]:.0f} nm')
print(f'petal 0 residual, last 20: {mod_p[-20:, 0].mean():+.0f} nm')
err = np.abs(meas_p[-20:, 0] - mod_p[-20:, 0])
print(f'measurement error, last 20: mean {err.mean():.0f} nm, max {err.max():.0f} nm')

print('\n=== history ===')
for n in (1, 2, 5):
    mod = rd(f'output/fig_hist{n}', 'resMod.fits')
    meas = rd(f'output/fig_hist{n}', 'measPist.fits')
    t = np.arange(mod.shape[0]) * STEP
    peak = np.abs(mod[GATE:, :5]).max() / 1200.0
    err = np.abs(meas[GATE:, :5] - mod[GATE:, :5])
    # capture: after each ejection the residual must return below 20 nm
    print(f'{n} piston(s): peak {peak:.1f} lambda, residual rms below gate '
          f'{np.sqrt((mod[GATE:, :5] ** 2).mean()):.0f} nm, '
          f'measurement error mean {err.mean():.0f} nm / max {err.max():.0f} nm')
