"""Generate the FPCF simulation configs and command histories on sauron (run from ~/andes_run).

fpcf_calib : no turbulence; the LIFT channels (SH 1150/1255 nm, 4 mas, defocus 330 nm) on noise-free 2 ms
             images of commanded pistons + nuisance modes (fpcf_modes_400 basis). Builds the FPCF constants.
fpcf_open  : the full ANDES dual-LIFT chain (andes_mmse_dual_lift2.yml, 0.65", M1/M2, MMSE pyramid loop),
             petal (LIFT) loop OPEN, common-path petal disturbance off, random pistons injected in the LIFT
             branch only and held for each 100 ms LIFT exposure. Stores the LIFT images, LIFT estimates, and
             the true residual modes (pistons + low orders) seen by the LIFT channels.
usage: python fpcf/make_runs.py [open_seconds] [magnitude] [tag]
"""
import sys
import copy
import numpy as np
import yaml
from astropy.io import fits

T_OPEN = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
MAG = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
TAG = sys.argv[3] if len(sys.argv) > 3 else 'm8'
DT = 0.002
EPOCH = 50                       # steps per LIFT exposure (dt 0.1 s)
rng = np.random.default_rng(11)


def save_hist(name, arr):
    h = fits.PrimaryHDU(arr.astype(np.float32))
    h.header['VERSION'] = 1
    h.writeto(f'calib_fpcf/time_hist/{name}.fits', overwrite=True)
    np.save(f'fpcf/{name}.npy', arr)


def strip_gui(d):
    for v in d.values():
        if isinstance(v, dict):
            v.pop('gui_pos', None)
    return d


import os
os.makedirs('calib_fpcf/data', exist_ok=True)
# data/ is a symlink to the read-only calib: make a real directory with links + our files
if os.path.islink('calib_fpcf/data'):
    os.unlink('calib_fpcf/data'); os.makedirs('calib_fpcf/data')
    for f in os.listdir('/raid2/andes/SPECULA_calib/data'):
        os.symlink('/raid2/andes/SPECULA_calib/data/' + f, 'calib_fpcf/data/' + f)

base = strip_gui(yaml.safe_load(open('config/ANDES/andes_mmse_dual_lift2.yml')))

# ------------------------------------------------------------------ fpcf_open
nsteps = int(round(T_OPEN / DT))
nep = nsteps // EPOCH
hist = np.zeros((nsteps, 20))
spans = []
for k in range(nep):
    span = 500.0 if k % 2 == 0 else 6000.0
    p = rng.uniform(-span, span, 5)
    hist[k * EPOCH:(k + 1) * EPOCH, :5] = p
    spans.append(span)
save_hist(f'fpcf_open_hist_{TAG}', hist)

cfg = copy.deepcopy(base)
cfg['main']['root_dir'] = './calib_fpcf'
cfg['main']['total_time'] = T_OPEN
cfg['wfs_source']['magnitude'] = MAG
cfg['disturbance_petals']['amp'] = [0] * 10
cfg['prop']['inputs']['common_layer_list'] = [x for x in cfg['prop']['inputs']['common_layer_list']
                                              if not x.startswith('aDM0')]
cfg['pist_gen'] = {'class': 'TimeHistoryGenerator', 'time_hist_object': f'fpcf_open_hist_{TAG}'}
cfg['dm_pist'] = {'class': 'DM', 'simul_params_ref': 'main', 'ifunc_object': 'fpcf_modes_400',
                  'nmodes': 20, 'height': 0, 'inputs': {'in_command': 'pist_gen.output'}}
cfg['ef_pist'] = {'class': 'ElectricFieldCombinator',
                  'inputs': {'in_ef1': 'aElectricFieldCombinator0.out_ef', 'in_ef2': 'dm_pist.out_layer'}}
for s in ('sh_pfs1', 'sh_pfs2'):
    cfg[s]['inputs']['in_ef'] = 'ef_pist.out_ef'
cfg['fpcf_ma'] = {'class': 'ModalAnalysis', 'ifunc_object': 'fpcf_modes_400', 'nmodes': 20,
                  'inputs': {'in_ef': 'prop.out_wfs_source_ef'}}
cfg['data_store']['store_dir'] = f'./output/fpcf_open_{TAG}/'
cfg['data_store']['inputs']['input_list'] = [
    'srRes-psf.out_sr', 'det1-detector1.out_pixels', 'det2-detector2.out_pixels',
    'lift1-liftestimator1.out_pistons', 'liftz1-liftestimator1.out_zern',
    'lift2-liftestimator2.out_pistons', 'liftz2-liftestimator2.out_zern',
    'unw-aPhaseUnwrapper0.out_pistons', 'ma-fpcf_ma.out_modes', 'inj-pist_gen.output']
yaml.safe_dump(cfg, open(f'fpcf/fpcf_open_{TAG}.yml', 'w'), sort_keys=False)

# ------------------------------------------------------------------ fpcf_calib
EPS = 20.0
rows, meta = [], []
rows.append(np.zeros(20)); meta.append(('flat', -1, -1))
for k in range(600):                                           # A: pistons only
    r = np.zeros(20); r[:5] = rng.uniform(-1300, 1300, 5); rows.append(r); meta.append(('base', -1, -1))
for m in range(15):                                            # B: +-eps on one mode
    for k in range(40):
        p = rng.uniform(-1300, 1300, 5)
        for sg in (1, -1):
            r = np.zeros(20); r[:5] = p; r[5 + m] = sg * EPS; rows.append(r); meta.append(('d1', m, sg))
for m in range(15):                                            # C: mixed second derivatives
    for m2 in range(m + 1, 15):
        for k in range(24):
            p = rng.uniform(-1300, 1300, 5)
            for s1, s2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                r = np.zeros(20); r[:5] = p; r[5 + m] = s1 * EPS; r[5 + m2] = s2 * EPS
                rows.append(r); meta.append(('d2', m * 15 + m2, s1 * 2 + s2))
for k in range(400):                                           # D: validation, random modes
    r = np.zeros(20); r[:5] = rng.uniform(-1300, 1300, 5); r[5:] = rng.normal(0, 15, 15)
    rows.append(r); meta.append(('val', -1, -1))
cal = np.array(rows)
save_hist('fpcf_calib_hist', cal)
np.save('fpcf/fpcf_calib_meta.npy', np.array(meta, dtype=object), allow_pickle=True)

c = {
    'main': {'class': 'SimulParams', 'root_dir': './calib_fpcf', 'pixel_pupil': 400, 'pixel_pitch': 0.0975,
             'total_time': round(len(cal) * DT, 6), 'time_step': DT, 'zenithAngleInDeg': 30.0},
    'wfs_source': copy.deepcopy(base['wfs_source']),
    'pupilstop': copy.deepcopy(base['pupilstop']),
    'static_disturbance': copy.deepcopy(base['static_disturbance']),
    'static_aber_LIFT': copy.deepcopy(base['static_aber_LIFT']),
    'cal_gen': {'class': 'TimeHistoryGenerator', 'time_hist_object': 'fpcf_calib_hist'},
    'dm_cal': {'class': 'DM', 'simul_params_ref': 'main', 'ifunc_object': 'fpcf_modes_400', 'nmodes': 20,
               'height': 0, 'inputs': {'in_command': 'cal_gen.output'}},
    'prop': {'class': 'AtmoPropagation', 'simul_params_ref': 'main', 'source_dict_ref': ['wfs_source'],
             'inputs': {'common_layer_list': ['pupilstop', 'dm_cal.out_layer']},
             'outputs': ['out_wfs_source_ef']},
    'comb': {'class': 'ElectricFieldCombinator',
             'inputs': {'in_ef1': 'prop.out_wfs_source_ef', 'in_ef2': 'static_aber_LIFT.out_layer'}},
}
for i in (1, 2):
    sh = copy.deepcopy(base[f'sh_pfs{i}']); sh['inputs']['in_ef'] = 'comb.out_ef'
    det = copy.deepcopy(base[f'detector{i}'])
    det.update({'dt': DT, 'photon_noise': False, 'readout_noise': False})
    det['inputs']['in_i'] = f'sh_pfs{i}.out_i'
    c[f'sh_pfs{i}'] = sh; c[f'detector{i}'] = det
c['data_store'] = {'class': 'DataStore', 'store_dir': './output/fpcf_calib/',
                   'inputs': {'input_list': ['det1-detector1.out_pixels', 'det2-detector2.out_pixels',
                                             'cmd-cal_gen.output']}}
yaml.safe_dump(c, open('fpcf/fpcf_calib.yml', 'w'), sort_keys=False)
print(f'open: {nsteps} steps, {nep} LIFT exposures; calib: {len(cal)} frames')
