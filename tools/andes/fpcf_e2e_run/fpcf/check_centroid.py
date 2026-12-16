"""Is the image centroid blind to the petal pistons? (fpcf_calib frames, noise-free, no residual)
Centroid of the full 200x200 frame and of the 20x20 window: spread over random pistons (base frames), and
sensitivity to tip/tilt (d1 frames of modes 0, 1 at +-20 nm)."""
import glob
import numpy as np
from astropy.io import fits

d = sorted(glob.glob('output/fpcf_calib/*/'))[-1]
meta = np.load('fpcf/fpcf_calib_meta.npy', allow_pickle=True)
kind = np.array([m[0] for m in meta]); arg = np.array([m[1] for m in meta]); sg = np.array([m[2] for m in meta])
yy, xx = np.mgrid[0:200, 0:200]
for ch in (1, 2):
    cube = fits.open(d + f'det{ch}.fits', memmap=True)[0].data
    def cen(sel, win=None):
        f = np.asarray(cube[sel], float)
        if win is not None:
            f = f[:, 90:110, 90:110]; y, x = yy[90:110, 90:110], xx[90:110, 90:110]
        else:
            y, x = yy, xx
        t = f.sum((1, 2))
        return (f * x).sum((1, 2)) / t, (f * y).sum((1, 2)) / t
    base = np.nonzero(kind == 'base')[0][:300]
    for name, win in (('full 200x200', None), ('window 20x20', 1)):
        cx, cy = cen(base, win)
        sens = []
        for m in (0, 1):
            ip = np.nonzero((kind == 'd1') & (arg == m) & (sg == 1))[0]
            im = np.nonzero((kind == 'd1') & (arg == m) & (sg == -1))[0]
            px, py = cen(ip, win); mx, my = cen(im, win)
            sens.append((np.mean(px - mx) / 40, np.mean(py - my) / 40, np.std(px - mx) / 40, np.std(py - my) / 40))
        print(f'ch{ch} {name}: centroid spread over random pistons x {cx.std():.4f} px, y {cy.std():.4f} px; '
              f'per nm tip -> (x {sens[0][0]:+.5f}, y {sens[0][1]:+.5f}) px [spread {sens[0][2]:.5f}], '
              f'tilt -> (x {sens[1][0]:+.5f}, y {sens[1][1]:+.5f}) px [spread {sens[1][3]:.5f}]')
        s = max(abs(sens[0][0]), abs(sens[0][1]), abs(sens[1][0]), abs(sens[1][1]))
        print(f'      -> piston-induced centroid noise equivalent to {max(cx.std(), cy.std()) / s:.1f} nm of tip-tilt')
