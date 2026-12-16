"""Build the FPCF mode basis for the ANDES 400-px pupil: calib_fpcf/ifunc/fpcf_modes_400.fits (20 modes).

0-4  : the 5 ANDES petal pistons (indicators of petal masks 2,3,4,5,0; mask 1 is the reference), 1 nm per unit
5-9  : the 5 ANDES Zernikes (tip, tilt, focus, astig x2), unit rms (nm)
10-19: 10 differential petal tip-tilts: per-petal x/y slopes, orthogonal to the 6 petal indicators and to modes
       5-9, orthonormalised, unit rms (nm)
Same file layout as ANDES_400pix_all_modes.fits (HDU1 (npts, nmodes) float32, HDU2 mask).
"""
import numpy as np
from astropy.io import fits

SRC = '/raid2/andes/SPECULA_calib/ifunc/'
h = fits.open(SRC + 'ANDES_400pix_all_modes.fits')
A = h[1].data.T.astype(float)                 # (10, npts)
mask = h[2].data
yy, xx = np.nonzero(mask)
PM = fits.open(SRC + 'ifunc_400p_6petals_ELT_mask.fits')[1].data.T.astype(float)   # (6, npts)
x = (xx - 199.5).astype(float); y = (yy - 199.5).astype(float)

raw = []
for j in range(6):
    sel = PM[j] > 0
    for v in (x, y):
        m = np.zeros_like(v); m[sel] = v[sel] - v[sel].mean()
        raw.append(m)
raw = np.array(raw).T                         # (npts, 12)
base = np.hstack([PM.T, A[5:].T])             # 6 indicators + 5 Zernikes
Q, _ = np.linalg.qr(base)
raw -= Q @ (Q.T @ raw)
U, S, _ = np.linalg.svd(raw, full_matrices=False)
print('petal tip-tilt singular values:', np.round(S, 3))
ptt = U[:, :10].T
ptt /= np.sqrt((ptt ** 2).mean(1))[:, None]
modes = np.vstack([A, ptt]).astype(np.float32)
G = modes @ modes.T / modes.shape[1]
print('cross-talk of ptt with modes 0-9 (max |<,>|):', np.abs(G[10:, :10]).max().round(6))
hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(modes.T, name='MYIMAGE1'),
                     fits.ImageHDU(mask.astype(np.float32), name='MYIMAGE2')])
hdul.writeto('calib_fpcf/ifunc/fpcf_modes_400.fits', overwrite=True)
np.save('fpcf/fpcf_modes_400.npy', modes)
np.save('fpcf/pupil_idx.npy', np.vstack([yy, xx]))
print('saved', modes.shape)
