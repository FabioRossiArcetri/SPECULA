"""Closed-loop ejection runs (make_eject_runs.py): python fpcf/analyze_eject.py [suffix]   (from ~/andes_run)
suffix: e.g. _m16_t300 for the runs of make_texp_runs.py (default: the magnitude-8, 100 ms runs).

Same definitions as analyze_closed.py: K Strehl (2200 nm) and the petal residual from the modal analysis of the
on-axis residual (6 petals, mean removed), after t >= 0.6 s; an event is a change of the disturbance; recovery is the
first time the petal rms falls below 100 nm before the next event. Added: an event is 'lost' if at the end of its
interval (last 100 ms before the next event) a petal is still beyond 575 nm (half a wavelength at 1150 nm), i.e. the
loop sits on a wrong fringe. Per case (1, 2, 5 petals) and pooled over the three cases (90 events).
"""
import glob
import sys
import numpy as np
from astropy.io import fits

SUF = sys.argv[1] if len(sys.argv) > 1 else ''
VARS = [('lift', 'LIFT, defocus, ANDES controller'), ('liftt', 'LIFT, defocus, protected controller'),
        ('fpcf', 'closed form, defocus, ANDES controller'), ('lift_plate', 'LIFT, even Zernike plate, ANDES controller'),
        ('fpcf_plate', 'closed form, even Zernike plate, ANDES controller'),
        ('lift_smooth', 'LIFT, smooth plate, ANDES controller'),
        ('fpcf_smooth', 'closed form, smooth plate, ANDES controller')]


def run(name, n):
    base, plate = name.split('_', 1) if '_' in name else (name, '')
    plate = '_' + plate if plate else ''
    ds = sorted(glob.glob(f'output/cl_{base}_ej{n}{SUF}{plate}/*/'))
    if not ds:
        return None
    d = ds[-1]
    sr = fits.getdata(d + 'srRes.fits').astype(float)
    ma = fits.getdata(d + 'ma.fits').astype(float)
    dist = fits.getdata(d + 'dist.fits').astype(float)
    t = np.arange(len(sr)) * 0.002
    p6 = np.hstack([ma[:, :5], np.zeros((len(ma), 1))])
    p6 -= p6.mean(1, keepdims=True)
    prms = np.sqrt((p6 ** 2).mean(1))
    pmax = np.abs(p6).max(1)
    g = t >= 0.6
    ch = np.nonzero(np.abs(np.diff(dist[:, :5], axis=0)).max(1) > 1)[0] + 1
    steps = t[ch]
    steps = steps[steps >= 0.4]
    ends = np.r_[steps[1:], t[-1] + 0.002]
    rec, lost = [], []
    for ts, te in zip(steps, ends):
        sel = (t >= ts) & (t < te)
        ok = np.nonzero(prms[sel] < 100)[0]
        rec.append(ok[0] * 0.002 if len(ok) else np.nan)
        lost.append(bool((pmax[(t >= te - 0.1) & (t < te)] > 575).any()))
    return dict(sr=sr[g], prms=prms[g], pmax=pmax[g], rec=np.array(rec), lost=np.array(lost))


rows = {}
for key, label in VARS:
    rs = {n: run(key, n) for n in (1, 2, 5)}
    if any(v is None for v in rs.values()):
        continue
    rows[key] = rs
    print(f'\n{label}')
    for n in (1, 2, 5, 'all'):
        if n == 'all':
            r = {k: np.concatenate([rs[m][k] for m in (1, 2, 5)]) for k in rs[1]}
        else:
            r = rs[n]
        print(f'  {str(n):>3s} petals: K SR mean {r["sr"].mean():.3f} (median {np.median(r["sr"]):.3f}); petal rms median '
              f'{np.median(r["prms"]):5.0f} nm; time beyond 575 nm {np.mean(r["pmax"] > 575)*100:5.1f}%; '
              f'{len(r["rec"])} events: recovery median {np.nanmedian(r["rec"])*1e3:4.0f} ms, never recovered '
              f'{np.sum(np.isnan(r["rec"]))}, lost (wrong fringe at the end) {np.sum(r["lost"])}')
np.save(f'fpcf/analyze_eject{SUF}.npy', rows, allow_pickle=True)
