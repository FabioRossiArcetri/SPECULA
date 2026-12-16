"""Fit the FPCF constants from the SPECULA calibration run (output/fpcf_calib_smooth/<latest>), both LIFT channels.

Window: 20x20, cropped once around the centre of gravity of the flat image (LIFT's CoG and crop rules).
Petal order inside FPCF: the 5 ANDES piston modes, then the reference petal (index 5, phase 0).
Saves fpcf/models_<ch>.pkl (pistons-only, 1st order, 2nd order) and prints validation numbers.
"""
import glob, math, pickle, sys
import numpy as np
from astropy.io import fits
from scipy import ndimage
sys.path.insert(0, 'fpcf')
import fpcf_lib as F

d = sorted(glob.glob('output/fpcf_calib_smooth/*/'))[-1]
cmd = fits.getdata(d + 'cmd.fits').astype(float)
meta = np.load('fpcf/fpcf_calib_meta.npy', allow_pickle=True)
LAMS = {1: 1150.0, 2: 1255.0}
EPS = 20.0
NM = 15


def lift_center(frame, th=0.05):
    t = th * frame.max()
    yc, xc = ndimage.center_of_mass(np.where(frame < t, 0, frame - t))
    return xc, yc


def crop_idx(center, side=20):
    r0 = int(math.ceil(center[1] - side // 2)); c0 = int(math.ceil(center[0] - side // 2))
    return r0, c0


def pist6(c):
    return np.hstack([c[..., :5], np.zeros(c.shape[:-1] + (1,))])


kind = np.array([m[0] for m in meta]); arg = np.array([m[1] for m in meta]); sg = np.array([m[2] for m in meta])
out = {}
for ch in (1, 2):
    h = fits.open(d + f'det{ch}.fits', memmap=True)
    cube = h[0].data
    flat = np.asarray(cube[0], float)
    xc, yc = lift_center(flat)
    r0, c0 = crop_idx((xc, yc))
    S = np.asarray(cube[:, r0:r0 + 20, c0:c0 + 20], float).reshape(len(cube), 400)
    print(f'channel {ch}: flat CoG (x, y) = ({xc:.2f}, {yc:.2f}), window rows {r0}:{r0+20} cols {c0}:{c0+20}, '
          f'flux in window {S[0].sum():.4g} of {flat.sum():.4g}')
    lam = LAMS[ch]
    base = (kind == 'base') | (kind == 'flat')
    model = F.FPCFModel.fit(lam, 5, S[base], pist6(cmd[base]))
    print(f'  pistons-only fit residual {model.fit_residual:.2e}')
    Sp, Sm, Pm = [], [], []
    for m in range(NM):
        ip = (kind == 'd1') & (arg == m) & (sg == 1); im = (kind == 'd1') & (arg == m) & (sg == -1)
        Sp.append(S[ip]); Sm.append(S[im]); Pm.append(pist6(cmd[ip]))
    model.fit_first(Sp, Sm, Pm, EPS)
    model.fit_second_diag(Sp, Sm, Pm, EPS)
    for m in range(NM):
        for m2 in range(m + 1, NM):
            sel = (kind == 'd2') & (arg == m * 15 + m2)
            q = {s: S[sel & (sg == s)] for s in (3, 1, -1, -3)}        # s1*2+s2: ++=3, +-=1, -+=-1, --=-3
            p = pist6(cmd[sel & (sg == 3)])
            model.fit_second_mixed(m, m2, q[3], q[1], q[-1], q[-3], p, EPS)
    import copy
    m1 = copy.deepcopy(model); m1.drop_second()
    m0 = F.FPCFModel.fit(lam, 5, S[base], pist6(cmd[base]))
    # validation: random pistons + 15 nm rms per mode
    val = kind == 'val'
    th = 2 * np.pi * pist6(cmd[val]) / lam
    cv = cmd[val][:, 5:]
    e0 = [np.linalg.norm(m0.image(t) - s) / np.linalg.norm(s) for t, s in zip(th, S[val])]
    e1 = [np.linalg.norm(m1.image(t, c) - s) / np.linalg.norm(s) for t, c, s in zip(th, cv, S[val])]
    e2 = [np.linalg.norm(model.image(t, c) - s) / np.linalg.norm(s) for t, c, s in zip(th, cv, S[val])]
    print(f'  validation (15 nm rms per mode): model error, pistons-only {np.mean(e0):.3f}, '
          f'1st order {np.mean(e1):.3f}, 2nd order {np.mean(e2):.3f}')
    out[ch] = {'m0': m0, 'm1': m1, 'm2': model, 'window': (r0, c0), 'flat_center': (xc, yc), 'norm': S[0].sum()}
pickle.dump(out, open('fpcf/models_smooth.pkl', 'wb'))
print('saved fpcf/models_smooth.pkl')
