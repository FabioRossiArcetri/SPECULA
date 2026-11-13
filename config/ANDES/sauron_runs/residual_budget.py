"""Residual budget of the sauron ANDES chain with the lantern in the loop (averages over 300-1200 ms).

total (from the Strehl, Marechal, K and J)      = sqrt( in-basis^2 + beyond-basis^2 )
in-basis (resMod: 4643 modes on base_400px_81acts, up to ~40 cycles/pupil)
   petal pistons: exact wavefront rms of sum_k p_k * petal_k over the pupil (piston removed)
   the rest, by mode-index group of the analysis basis
beyond basis = sqrt(total^2 - in-basis^2): fitting error and aliasing above the basis
"""
import contextlib
import glob
import io
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, r"C:\Users\fabio\Python\PLREC")
os.environ["CBEAM_LANTERN"] = "pl19_1200"
os.environ.setdefault("CBEAM_BACKEND", "numpy")
from ml_reconstruct.simulate import bp                                    # noqa: E402

R = r"C:\Users\fabio\Python\sauron-andes\results"
GROUPS = [(0, 2), (2, 10), (10, 100), (100, 1000), (1000, 4000), (4000, 4643)]
with contextlib.redirect_stdout(io.StringIO()):
    p = bp.get_simulation_parameters(lantern="pl19_1200")
    f = bp.load_ifunc(p["ifunc_file"])
PET = np.asarray(f.influence_function)[:5]                 # unit pistons on petals 0..4 (pupil pixels)

CASES = [("loop_open_08", "0.8\", piston loop open"), ("loop_cf_08", "0.8\", closed form"),
         ("loop_cf_06", "0.6\", closed form"), ("budget_noatmo", "no atmosphere: M1+M2 only"),
         ("budget_atmo", "0.8\", atmosphere only")]
for case, label in CASES:
    hits = sorted(glob.glob(os.path.join(R, case, "*")))
    if not hits:
        print(f"{label:28s} (missing)"); continue
    d = hits[-1]
    rd = lambda n: np.asarray(fits.getdata(os.path.join(d, n)), float)
    s = slice(150, None)
    K, J, res, mod = np.ravel(rd("srK.fits"))[s], np.ravel(rd("srJ.fits"))[s], rd("resPetal.fits")[s, :5], rd("resMod.fits")[s]
    sig = lambda sr, wl: wl / (2 * np.pi) * np.sqrt(-np.log(np.clip(sr.mean(), 1e-6, 1)))
    tot_K, tot_J = sig(K, 2200.0), sig(J, 1250.0)
    inb = np.sqrt(np.mean((mod ** 2).sum(1)))
    w = res @ PET                                           # (steps, pixels)
    w = w - w.mean(1, keepdims=True)
    pet_wf = np.sqrt(np.mean(w ** 2))
    rest = np.sqrt(max(inb ** 2 - pet_wf ** 2, 0))
    beyond = np.sqrt(max(tot_K ** 2 - inb ** 2, 0))
    grp = [np.sqrt(np.mean((mod[:, a:b] ** 2).sum(1))) for a, b in GROUPS]
    print(f"{label:28s} Strehl K {K.mean():.2f} J {J.mean():.2f} -> total {tot_K:4.0f} nm (K) / {tot_J:4.0f} nm (J); "
          f"in basis {inb:4.0f}: petal pistons {pet_wf:4.0f} (amplitude rms {np.sqrt(np.mean(res**2)):4.0f}), "
          f"other {rest:4.0f}; beyond basis {beyond:4.0f}")
    print(" " * 30 + "mode groups " + ", ".join(f"{a}-{b - 1}: {g:.0f}" for (a, b), g in zip(GROUPS, grp)))
