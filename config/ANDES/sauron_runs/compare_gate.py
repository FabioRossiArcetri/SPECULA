"""Compare the timeline runs without and with the piston-loop gate (results/<case>/<latest>/)."""
import glob
import os

import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = r"C:\Users\fabio\Python\sauron-andes\results"
CASES = {"atmo": ["timeline_atmo", "gate_atmo_4800", "gate_atmo_8000"],
         "postao": ["timeline_postao", "gate_postao_4800", "gate_postao_8000"]}
WIN = ((0, 200), (200, 300), (300, 340), (340, 600), (600, 1000))


def load(case):
    hits = sorted(glob.glob(os.path.join(R, case, "*")))
    if not hits:
        return None
    d = hits[-1]
    rd = lambda n: np.asarray(fits.getdata(os.path.join(d, n)), float)
    return dict(srK=rd("srK.fits"), srJ=rd("srJ.fits"), res=rd("resPetal.fits")[:, :5],
                meas=rd("pistMeas.fits")[:, :5], dir=d)


fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
for col, (kind, names) in enumerate(CASES.items()):
    for name in names:
        r = load(name)
        if r is None:
            print(name, "missing"); continue
        t = np.arange(len(r["srK"])) * 2.0
        rms = np.sqrt(np.mean(r["res"] ** 2, axis=1))
        err = np.sqrt(np.mean((r["meas"] - r["res"]) ** 2, axis=1))
        print(f"{name}  ({os.path.basename(r['dir'])})")
        for lo, hi in WIN:
            s = (t >= lo) & (t < hi)
            if not s.any():
                continue
            print(f"   {lo:4d}-{hi:4d} ms: K {r['srK'][s].mean():.2f} (jitter {np.abs(np.diff(r['srK'][s])).mean():.3f}),"
                  f" J {r['srJ'][s].mean():.2f}; petal rms median {np.median(rms[s]):7.0f} max {rms[s].max():7.0f} nm;"
                  f" meas err median {np.median(err[s]):6.0f} nm")
        axes[0, col].plot(t, r["srK"], lw=1, label=name)
        axes[1, col].semilogy(t, np.maximum(rms, 1), lw=1, label=name)
    axes[0, col].set_title(kind); axes[0, col].set_ylabel("K Strehl"); axes[0, col].legend(fontsize=8)
    axes[1, col].set_ylabel("petal rms [nm]"); axes[1, col].set_xlabel("time [ms]")
    for a in axes[:, col]:
        a.axvline(200, c="0.5", ls="--"); a.axvline(300, c="0.5", ls=":")
out = r"C:\Users\fabio\AppData\Local\Temp\claude\b5f8930defd14328\ee28cf0b-ddcf-47cb-97b8-3ed59d4cf857\scratchpad\cl\gate_compare.png"
fig.savefig(out, dpi=75)
print(out)
