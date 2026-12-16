"""Residual-averaged FPCF calibration: the full ANDES chain with an independent turbulence seed, a new random
piston vector on the LIFT branch at every 2 ms step, noise-free 2 ms LIFT images, no LIFT estimators.
A regression of these frames on the pair features (and on the measured low orders) gives the expected image
under the AO residual: the constants for 100 ms exposures.  usage: python fpcf/make_rescal.py [seconds] [seed]
"""
import sys, copy
import numpy as np
import yaml
from astropy.io import fits

T = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 3
rng = np.random.default_rng(100 + SEED)
n = int(round(T / 0.002))
hist = np.zeros((n, 20)); hist[:, :5] = rng.uniform(-1300, 1300, (n, 5))
h = fits.PrimaryHDU(hist.astype(np.float32)); h.header['VERSION'] = 1
h.writeto(f'calib_fpcf/time_hist/fpcf_rescal_hist_s{SEED}.fits', overwrite=True)

cfg = yaml.safe_load(open('fpcf/fpcf_open_m8.yml'))
for k in ('liftestimator1', 'liftestimator2', 'aPhaseUnwrapper0', 'aIntegrator0', 'aIntegrator1',
          'aBaseOperation1', 'aDM0', 'aScheduleGenerator0', 'aModalAnalysis0'):
    cfg.pop(k, None)
cfg['main']['total_time'] = T
cfg['atmo']['seed'] = SEED
cfg['pist_gen']['time_hist_object'] = f'fpcf_rescal_hist_s{SEED}'
for i in (1, 2):
    cfg[f'detector{i}'].update({'dt': 0.002, 'photon_noise': False, 'readout_noise': False})
cfg['data_store']['store_dir'] = f'./output/fpcf_rescal_s{SEED}/'
cfg['data_store']['inputs']['input_list'] = ['det1-detector1.out_pixels', 'det2-detector2.out_pixels',
                                             'ma-fpcf_ma.out_modes', 'inj-pist_gen.output', 'srRes-psf.out_sr']
yaml.safe_dump(cfg, open(f'fpcf/fpcf_rescal_s{SEED}.yml', 'w'), sort_keys=False)
print(f'{n} frames, seed {SEED}')
