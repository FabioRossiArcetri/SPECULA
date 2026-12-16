"""Integration-time test (run from ~/andes_run): python fpcf/make_integ_runs.py

Open-loop runs of the full ANDES chain like fpcf_open_m<mag> (petal loop open, random pistons injected on the LIFT
branch only), but each piston set is held for 1 s = 10 LIFT exposures of 100 ms, so that 1, 2, 5 or 10 consecutive
frames can be co-added offline into exposures of 0.1-1 s with the same pistons. The LIFT channels have no read noise
(CCD readout_level 0), so a sum of M frames is exactly an exposure of M x 100 ms.
Spans alternate +-0.5 / +-6 um per set, as in fpcf_open_*. 40 s per run: 40 sets, the first (AO transient) skipped.
NGS magnitudes 8, 14, 16, 17 (the same star drives the pyramid loop), defocus and the recommended plate.
Writes calib_fpcf/time_hist/fpcf_hold.fits, fpcf/fpcf_hold_m<mag>.yml and fpcf/fpcf_hold_m<mag>_plate.yml.
"""
import numpy as np
import yaml
from astropy.io import fits

T, DT, HOLD = 40.0, 0.002, 500
src = open('fpcf/make_plate_runs.py').read().split('\nfor name in')[0]
ns = {}
exec(src, ns)
to_plate = ns['to_plate']

rng = np.random.default_rng(23)
n = int(round(T / DT))
hist = np.zeros((n, 20))
for k in range(n // HOLD):
    span = 500.0 if k % 2 == 0 else 6000.0
    hist[k * HOLD:(k + 1) * HOLD, :5] = rng.uniform(-span, span, 5)
h = fits.PrimaryHDU(hist.astype(np.float32))
h.header['VERSION'] = 1
h.writeto('calib_fpcf/time_hist/fpcf_hold.fits', overwrite=True)
np.save('fpcf/fpcf_hold.npy', hist)

base = yaml.safe_load(open('fpcf/fpcf_open_m8.yml'))
for mag in (8, 14, 16, 17):
    cfg = yaml.safe_load(yaml.safe_dump(base))
    cfg['main']['total_time'] = T
    cfg['wfs_source']['magnitude'] = float(mag)
    cfg['pist_gen']['time_hist_object'] = 'fpcf_hold'
    name = f'fpcf_hold_m{mag}'
    cfg['data_store']['store_dir'] = f'./output/{name}/'
    yaml.safe_dump(cfg, open(f'fpcf/{name}.yml', 'w'), sort_keys=False)
    yaml.safe_dump(to_plate(cfg, name), open(f'fpcf/{name}_plate.yml', 'w'), sort_keys=False)
    print(f'wrote fpcf/{name}.yml and _plate.yml')
