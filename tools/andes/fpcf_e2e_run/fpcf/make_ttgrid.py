"""Calibration on a grid of global tip-tilt: 7x7 (tip, tilt) in {-120..120} nm x 64 random piston vectors,
noise-free 2 ms images, no turbulence (same optics as fpcf_calib). usage: python fpcf/make_ttgrid.py"""
import numpy as np
import yaml
from astropy.io import fits

rng = np.random.default_rng(21)
G = np.arange(-120, 121, 40.0)
rows, meta = [], []
for i, tip in enumerate(G):
    for j, tilt in enumerate(G):
        for k in range(64):
            r = np.zeros(20); r[:5] = rng.uniform(-1300, 1300, 5); r[5] = tip; r[6] = tilt
            rows.append(r); meta.append((i, j))
cal = np.array(rows)
h = fits.PrimaryHDU(cal.astype(np.float32)); h.header['VERSION'] = 1
h.writeto('calib_fpcf/time_hist/fpcf_ttgrid_hist.fits', overwrite=True)
np.save('fpcf/fpcf_ttgrid_hist.npy', cal); np.save('fpcf/fpcf_ttgrid_meta.npy', np.array(meta)); np.save('fpcf/fpcf_ttgrid_axis.npy', G)
c = yaml.safe_load(open('fpcf/fpcf_calib.yml'))
c['cal_gen']['time_hist_object'] = 'fpcf_ttgrid_hist'
c['main']['total_time'] = round(len(cal) * 0.002, 6)
c['data_store']['store_dir'] = './output/fpcf_ttgrid/'
yaml.safe_dump(c, open('fpcf/fpcf_ttgrid.yml', 'w'), sort_keys=False)
print(len(cal), 'frames')
