"""Closed-loop ejection runs for the dual-LIFT petal sensor (run from ~/andes_run): python fpcf/make_eject_runs.py

The ejection protocol of the photonic-lantern study (gate/make_ejections_100ms.py: 1, 2 or 5 petals ejected at a
time, seeds 1/2/3, new random amplitudes at every event, undriven petals back to zero, common path through
dm_petals), scaled to this sensor:
  * one event every 1 s (10 LIFT exposures of 100 ms) instead of every 100 ms (50 lantern frames of 2 ms):
    a LIFT-based loop needs one exposure plus the loop delay to react at all;
  * amplitudes uniform in +-3.4 um instead of +-9.6 um, so that every step (new - old, up to 6.8 um) stays inside
    the +-6.87 um capture of the 1150/1255 nm unwrap; larger steps alias by one synthetic wavelength (13.7 um)
    for any estimator;
  * the driven petals are drawn at random at every event (the lantern study drove the first n petals);
  * 30 s per run, first event at 0.5 s (when the ANDES schedule closes the petal loop): 30 events per run.
Everything else is the ANDES configuration of the cl_* runs: turbulence seed 2, 0.65", magnitude 8.

Writes calib_fpcf/time_hist/fpcf_ej<n>_s<seed>.fits and fpcf/cl_<variant>_ej<n>.yml for
  lift (ANDES controller), fpcf (ANDES controller), liftt (LIFT, tuned protected PetalController), defocus;
  lift_plate, fpcf_plate: the same with the recommended plate (see make_plate_runs.py).
"""
import copy
import numpy as np
import yaml
from astropy.io import fits

T, DT, A, FIRST, PER = 30.0, 0.002, 3400.0, 250, 500
src = open('fpcf/make_plate_runs.py').read().split('\nfor name in')[0]
ns = {}
exec(src, ns)
to_plate = ns['to_plate']

n_steps = int(round(T / DT))
TEMPL = {'lift': 'cl_lift_rnd3o', 'fpcf': 'cl_fpcf_rnd3o', 'liftt': 'cl_lift_rnd3t'}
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
    steps = np.abs(np.diff(h[:, :5], axis=0)).max()
    hh = fits.PrimaryHDU(h.astype(np.float32))
    hh.header['VERSION'] = 1
    hh.writeto(f'calib_fpcf/time_hist/fpcf_ej{n}_s{seed}.fits', overwrite=True)
    print(f'ej{n}: {nev} events, largest step {steps:.0f} nm')
    for var, tmpl in TEMPL.items():
        cfg = yaml.safe_load(open(f'fpcf/{tmpl}.yml'))
        cfg['main']['total_time'] = T
        assert cfg['disturbance_petals']['class'] == 'TimeHistoryGenerator'
        cfg['disturbance_petals']['time_hist_object'] = f'fpcf_ej{n}_s{seed}'
        name = f'cl_{var}_ej{n}'
        cfg['data_store']['store_dir'] = f'./output/{name}/'
        yaml.safe_dump(cfg, open(f'fpcf/{name}.yml', 'w'), sort_keys=False)
        if var in ('lift', 'fpcf'):
            out = to_plate(cfg, name)
            for k in ('fpcf1', 'fpcf2'):
                if k in out:
                    out[k]['model_file'] = 'fpcf/models_plate.pkl'
            yaml.safe_dump(out, open(f'fpcf/{name}_plate.yml', 'w'), sort_keys=False)
print('configs written')
