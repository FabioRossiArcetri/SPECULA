"""Steady closed-loop table on the sauron ANDES chain (results/loop_*), averaged over 300-1200 ms.

Measurement errors use the unwrapper's raw estimate (pistRaw) when the run stored it -- with the
wrong-fringe rejection on, pistMeas is 0 on the rejected steps -- and the rejected share is reported.
"""
import glob
import os
import sys

import numpy as np
from astropy.io import fits

R = r"C:\Users\fabio\Python\sauron-andes\results"
WL = np.arange(1100, 1301, 10.0)               # the 21 wavelengths of the dispersed models
T0 = 150                                       # step 150 = 300 ms
CASES = sys.argv[1:] or ["loop_cf_08", "loop_omp_08", "loop_cf_06", "loop_open_08"]


def wrap(x, period):
    return (x + period / 2) % period - period / 2


for case in CASES:
    hits = sorted(glob.glob(os.path.join(R, case, "*")))
    if not hits:
        print(case, "missing"); continue
    d = hits[-1]
    have = lambda n: os.path.exists(os.path.join(d, n))
    rd = lambda n: np.asarray(fits.getdata(os.path.join(d, n)), float)
    s = slice(T0, None)
    K, J = np.ravel(rd("srK.fits"))[s], np.ravel(rd("srJ.fits"))[s]
    res, mod = rd("resPetal.fits")[s, :5], rd("resMod.fits")[s]
    meas = rd("pistRaw.fits")[s, :5] if have("pistRaw.fits") else rd("pistMeas.fits")[s, :5]
    rej = rd("rejected.fits")[s, :5].mean() * 100 if have("rejected.fits") else np.nan
    thr = rd("through.fits")[s].mean()
    petal = np.sqrt(np.mean(res ** 2))
    err = meas - res
    wrong = 100 * np.mean(np.abs(err) > WL.min() / 2)
    tot = np.sqrt((mod ** 2).sum(1)).mean()
    line = (f"{case:12s} [{os.path.basename(d)}] K {K.mean():.2f} J {J.mean():.2f}; AO residual {tot:4.0f} nm; "
            f"petal amp rms {petal:4.0f} nm; throughput {thr:.2f}")
    if have("wrapped.fits") and "open" not in case:
        w = np.transpose(rd("wrapped.fits")[s][:, :5, :], (0, 2, 1))
        perl = np.median(np.abs(wrap(w - res[:, None, :], WL[None, :, None])))
        line += (f"\n{'':12s} median |error|: per-lambda {perl:4.0f} nm, unwrapped {np.median(np.abs(err)):4.0f} nm; "
                 f"wrong fringes {wrong:4.1f}%; rejected {rej:4.1f}%")
    print(line)
