"""Fit the tip-tilt grid model from output/fpcf_ttgrid (and test it on fpcf_calib d1 frames of tip/tilt +-20 nm).
Saves fpcf/models_tt.pkl: {ch: TTGridModel}."""
import glob, sys, pickle
import numpy as np
from astropy.io import fits
sys.path.insert(0, 'fpcf')
import fpcf_lib as F

d = sorted(glob.glob('output/fpcf_ttgrid/*/'))[-1]
cmd = np.load('fpcf/fpcf_ttgrid_hist.npy'); meta = np.load('fpcf/fpcf_ttgrid_meta.npy'); axis = np.load('fpcf/fpcf_ttgrid_axis.npy')
clean = pickle.load(open('fpcf/models.pkl', 'rb'))
dc = sorted(glob.glob('output/fpcf_calib/*/'))[-1]
cmeta = np.load('fpcf/fpcf_calib_meta.npy', allow_pickle=True); ccmd = np.load('fpcf/fpcf_calib_hist.npy')
kind = np.array([m[0] for m in cmeta]); arg = np.array([m[1] for m in cmeta]); sg = np.array([m[2] for m in cmeta])
p6 = lambda c: np.hstack([c[:, :5], np.zeros((len(c), 1))])
out = {}
for ch, lam in ((1, 1150.0), (2, 1255.0)):
    r0, c0 = clean[ch]['window']
    cube = fits.open(d + f'det{ch}.fits', memmap=True)[0].data
    S = np.asarray(cube[:, r0:r0 + 20, c0:c0 + 20], float).reshape(len(cube), 400)
    nt = len(axis)
    B = np.zeros((nt, nt, 400)); Wg = np.zeros((nt, nt, 400, 30)); res = []
    for i in range(nt):
        for j in range(nt):
            sel = (meta[:, 0] == i) & (meta[:, 1] == j)
            m = F.FPCFModel.fit(lam, 5, S[sel], p6(cmd[sel]))
            B[i, j], Wg[i, j] = m.b, m.W; res.append(m.fit_residual)
    # centroid -> tip-tilt (affine), from all frames
    f = np.asarray(cube, float)
    yy, xx = np.mgrid[0:200, 0:200]
    t = f.sum((1, 2)); cx = (f * xx).sum((1, 2)) / t; cy = (f * yy).sum((1, 2)) / t
    X = np.vstack([cx, cy, np.ones_like(cx)]).T
    A, *_ = np.linalg.lstsq(X, cmd[:, 5:7], rcond=None)
    err = X @ A - cmd[:, 5:7]
    g = F.TTGridModel(lam, 5, axis, B, Wg, A.T)
    # off-grid test: calib d1 frames, tip or tilt at +-20 nm (between grid nodes 0 and 40)
    cc = fits.open(dc + f'det{ch}.fits', memmap=True)[0].data
    errs = []
    for m in (0, 1):
        for s_ in (1, -1):
            sel = np.nonzero((kind == 'd1') & (arg == m) & (sg == s_))[0]
            for k in sel[:20]:
                img = np.asarray(cc[k, r0:r0 + 20, c0:c0 + 20], float).ravel()
                tt = ccmd[k, 5:7]
                mod = g.at(*tt).image(2 * np.pi * p6(ccmd[[k]])[0] / lam)
                errs.append(np.linalg.norm(mod - img) / np.linalg.norm(img))
    print(f'ch{ch}: grid fits residual max {max(res):.1e}; centroid->TT rms error {np.sqrt((err**2).mean(0)).round(2)} nm; '
          f'off-grid (tip/tilt 20 nm) model error {np.mean(errs):.1e} (clean model without TT: '
          f'{np.mean([np.linalg.norm(clean[ch]["m0"].image(2*np.pi*p6(ccmd[[k]])[0]/lam) - np.asarray(cc[k, r0:r0+20, c0:c0+20], float).ravel())/np.linalg.norm(np.asarray(cc[k, r0:r0+20, c0:c0+20], float)) for k in np.nonzero((kind=="d1")&(arg==0))[0][:20]]):.1e})')
    out[ch] = {'tt': g, 'window': (r0, c0)}
pickle.dump(out, open('fpcf/models_tt.pkl', 'wb'))
print('saved fpcf/models_tt.pkl')
