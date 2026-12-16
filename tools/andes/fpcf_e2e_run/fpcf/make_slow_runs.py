"""Closed-loop ejection runs with SLOW events, for long LIFT exposures (run from ~/andes_run):
    python fpcf/make_slow_runs.py <period_s> <T_ms> <mag> [<mag> ...]

Same protocol as make_eject_runs.py (1, 2 or 5 petals at a time, seeds 1/2/3, amplitudes uniform in +-3.4 um,
undriven petals back to zero, first event at 0.5 s, 30 s per run), but one event every <period_s> seconds, so that a
loop updated every <T_ms> ms gets several corrections per event. Configs are copied from the smooth-plate
exposure-time runs cl_<est>_ej<n>_m<mag>_t<T>_smooth.yml (make_texp_runs.py), changing only the disturbance time
history and the store directory. The ANDES controller is unchanged (not retuned for the longer exposure).

Writes calib_fpcf/time_hist/fpcf_ej<n>_s<seed>_p<period>.fits and fpcf/cl_<est>_ej<n>_m<mag>_t<T>_p<period>_smooth.yml;
prints the run names. Analyse with: python fpcf/analyze_eject.py _m<mag>_t<T>_p<period>
"""
import sys
import numpy as np
import yaml
from astropy.io import fits

per_s, tms = float(sys.argv[1]), int(sys.argv[2])
mags = [float(m) for m in sys.argv[3:]]
T, DT, A, FIRST = 30.0, 0.002, 3400.0, 250
PER = int(round(per_s / DT))
ptag = f'p{per_s:g}'
n_steps = int(round(T / DT))
for n, seed in ((1, 1), (2, 2), (5, 3)):
    rng = np.random.default_rng(seed)
    h = np.zeros((n_steps, 10))
    cur = np.zeros(5)
    nev = 0
    for k in range(n_steps):
        if k >= FIRST and (k - FIRST) % PER == 0:
            cur = np.zeros(5)
            idx = rng.choice(5, n, replace=False)
            cur[idx] = rng.uniform(-A, A, n)
            nev += 1
        h[k, :5] = cur
    hh = fits.PrimaryHDU(h.astype(np.float32))
    hh.header['VERSION'] = 1
    hh.writeto(f'calib_fpcf/time_hist/fpcf_ej{n}_s{seed}_{ptag}.fits', overwrite=True)
    print(f'ej{n}: {nev} events, largest step {np.abs(np.diff(h[:, :5], axis=0)).max():.0f} nm', file=sys.stderr)

names = []
for mag in mags:
    for n, seed in ((1, 1), (2, 2), (5, 3)):
        for est in ('lift', 'fpcf'):
            src = f'fpcf/cl_{est}_ej{n}_m{mag:g}_t{tms}_smooth.yml'
            cfg = yaml.safe_load(open(src))
            assert cfg['disturbance_petals']['time_hist_object'] == f'fpcf_ej{n}_s{seed}', src
            assert abs(cfg['main']['total_time'] - T) < 1e-9, src
            cfg['disturbance_petals']['time_hist_object'] = f'fpcf_ej{n}_s{seed}_{ptag}'
            name = f'cl_{est}_ej{n}_m{mag:g}_t{tms}_{ptag}_smooth'
            cfg['data_store']['store_dir'] = f'./output/{name}/'
            yaml.safe_dump(cfg, open(f'fpcf/{name}.yml', 'w'), sort_keys=False)
            names.append(name)
print(' '.join(names))
