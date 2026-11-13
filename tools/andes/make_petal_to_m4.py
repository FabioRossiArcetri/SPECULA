"""Petal pistons on M4: the matrix that turns the five petal-piston commands into M4 modal commands.

The petal-piston loop drives M4 itself (one mirror): its command, through this matrix (an MVM object),
is added to the high-order command. Each column is the least-squares M4 modal command of one unit petal
piston (the petal-piston modes of the 'ANDES_400pix_all_modes' basis), on the first n_modes M4 modes;
the M4 modes reproduce a petal piston to 99.99% of its variance (the rest is on the spider edges).

    python tools/andes/make_petal_to_m4.py --root calib_sauron
        -> <root>/rec/M4_4000modes_from_petal_pistons.fits  (Matrix, 4000 x 5)
"""
import argparse
import os

import numpy as np
from astropy.io import fits

import specula
specula.init(-1, precision=1)
from iteras.data_objects.matrix import Matrix  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='calib_sauron', help='calibration root (ifunc/ and rec/ below it)')
ap.add_argument('--m4', default='ANDES_400pix_79nacts_cir__5zern_10000.0cn_OOMAO_hexObstr')
ap.add_argument('--petals', default='ANDES_400pix_all_modes')
ap.add_argument('--n-modes', type=int, default=4000)
ap.add_argument('--n-petals', type=int, default=5)
ap.add_argument('--tag', default='M4_4000modes_from_petal_pistons')
a = ap.parse_args()

M = np.asarray(fits.getdata(os.path.join(a.root, 'ifunc', a.m4 + '.fits'), 1), float)[:, :a.n_modes]
P = np.asarray(fits.getdata(os.path.join(a.root, 'ifunc', a.petals + '.fits'), 1), float)[:, :a.n_petals]
X, *_ = np.linalg.lstsq(M, P, rcond=None)                 # (n_modes, n_petals)
R = P - M @ X
R -= R.mean(0)
Pc = P - P.mean(0)
print('captured variance per petal piston:', np.round(1 - (R ** 2).sum(0) / (Pc ** 2).sum(0), 5))
out = os.path.join(a.root, 'rec', a.tag + '.fits')
Matrix(X.astype(np.float32)).save(out, overwrite=True)
print('saved', out, X.shape)
