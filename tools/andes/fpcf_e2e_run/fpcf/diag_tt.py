"""Diagnose the exact-TT variant on the open run: centroid TT vs true exposure-mean TT; grid model with the TRUE TT."""
import glob, sys, pickle
import numpy as np
from astropy.io import fits
sys.path.insert(0, 'fpcf')
import fpcf_lib as F
tag = sys.argv[1] if len(sys.argv) > 1 else 'm8'
d = sorted(glob.glob(f'output/fpcf_open_{tag}/*/'))[-1]
tr = np.load(f'fpcf/truth_{tag}.npz'); tp, lo, K = tr['true_p'], tr['lo_mean'], int(tr['K'])
ttm = pickle.load(open('fpcf/models_tt.pkl', 'rb')); clean = pickle.load(open('fpcf/models.pkl', 'rb'))
sk = np.arange(3, K)
for ch, lam in ((1, 1150.0),):
    cube = fits.getdata(d + f'det{ch}.fits').astype(float)
    r0, c0 = clean[ch]['window']
    g = ttm[ch]['tt']
    cen = np.array([g.tt_from_frame(f) for f in cube])
    for i, n in enumerate(('tip', 'tilt')):
        print(f'{n}: corr(centroid, truth) {np.corrcoef(cen[sk, i], lo[sk, i])[0,1]:.2f}; rms truth {lo[sk,i].std():.1f}, '
              f'rms centroid {cen[sk,i].std():.1f}, rms diff {np.std(cen[sk,i]-lo[sk,i]):.1f}, mean diff {np.mean(cen[sk,i]-lo[sk,i]):.1f} nm')
    for name, ttsrc in (('centroid TT', cen), ('true TT (oracle)', lo[:, :2]), ('zero TT (= clean)', np.zeros((K, 2)))):
        e = []
        for k in sk:
            m = g.at(*ttsrc[k])
            th = F.fpcf(m, cube[k, r0:r0+20, c0:c0+20].ravel())[0]
            e.append(F.wrap(th[:5] - 2*np.pi*tp[k]/lam) * lam / (2*np.pi))
        e = np.array(e)
        print(f'  grid model with {name:18s}: rms {np.sqrt((e**2).mean()):.1f} nm')
