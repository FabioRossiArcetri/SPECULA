"""Closed-loop ANDES dual-channel petal loop: LIFT vs FPCF on the same chain (andes_mmse_dual_lift2.yml).

usage: python fpcf/make_closed.py <seconds> <seeing> <magnitude> <tag> [model_file] [variant] [use_cov] [scenario]
scenario: 'sq' (the config's 1600 nm square wave on petal 0 at 1 Hz) or 'rnd' (all 5 petals: new random pistons
uniform in +-4 um every 1 s, common path, i.e. seen by the pyramid too).
Creates fpcf/cl_{lift,fpcf,open}_<tag>.yml. Everything is the ANDES config (turbulence seed 2, M1/M2, MMSE
pyramid loop + soft limiter, 1600 nm square-wave petal disturbance at 1 Hz, PhaseUnwrapper, integrators),
except the estimator objects (Lift -> FpcfEstimator) and, for 'open', the petal DM removed from the path.
"""
import sys, copy
import yaml

T, SEEING, MAG, TAG = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
MODEL = sys.argv[5] if len(sys.argv) > 5 else 'fpcf/models_rescal_s3.pkl'
VARIANT = sys.argv[6] if len(sys.argv) > 6 else 'R0'
USE_COV = (sys.argv[7] != '0') if len(sys.argv) > 7 else True
SCEN = sys.argv[8] if len(sys.argv) > 8 else 'sq'
CTRL = sys.argv[9] if len(sys.argv) > 9 else 'old'     # 'new': PetalController replaces unwrapper + integrators
AMP = float(sys.argv[10]) if len(sys.argv) > 10 else 4000.0   # rnd: positions uniform in +-AMP (steps up to 2 AMP)
import numpy as np
from astropy.io import fits
base = yaml.safe_load(open('config/ANDES/andes_mmse_dual_lift2.yml'))
for v in base.values():
    if isinstance(v, dict):
        v.pop('gui_pos', None)
base['main']['root_dir'] = './calib_fpcf'
base['main']['total_time'] = T
base['seeing']['constant'] = [SEEING]
base['wfs_source']['magnitude'] = MAG
if SCEN == 'rnd':
    rng = np.random.default_rng(7)
    n = int(round(T / 0.002)); per = 500
    h = np.zeros((n, 10))
    for k in range(0, n, per):
        if k >= 250:                                  # first random step at 0.5 s, then every 1 s
            h[k:k + per, :5] = rng.uniform(-AMP, AMP, 5)
    h = np.roll(h, -250, 0); h[-250:] = h[-251]
    hh = fits.PrimaryHDU(h.astype(np.float32)); hh.header['VERSION'] = 1
    hh.writeto(f'calib_fpcf/time_hist/fpcf_rnd_{TAG}.fits', overwrite=True)
    base['disturbance_petals'] = {'class': 'TimeHistoryGenerator', 'time_hist_object': f'fpcf_rnd_{TAG}'}
base['fpcf_ma'] = {'class': 'ModalAnalysis', 'ifunc_object': 'fpcf_modes_400', 'nmodes': 20,
                   'inputs': {'in_ef': 'prop.out_wfs_source_ef'}}
store = ['srRes-psf.out_sr', 'ma-fpcf_ma.out_modes', 'unw-aPhaseUnwrapper0.out_pistons',
         'unwU-aPhaseUnwrapper0.out_pistonsU', 'dist-disturbance_petals.output']
for name in ('lift', 'fpcf', 'open'):
    c = copy.deepcopy(base)
    c['data_store']['store_dir'] = f'./output/cl_{name}_{TAG}/'
    st = list(store)
    if name == 'fpcf':
        for i in (1, 2):
            c.pop(f'liftestimator{i}')
            c[f'fpcf{i}'] = {'class': 'FpcfEstimator', 'model_file': MODEL, 'channel': i, 'variant': VARIANT,
                             'use_cov': USE_COV, 'inputs': {'in_pixels': f'detector{i}.out_pixels'}}
            c['aPhaseUnwrapper0']['inputs'][f'in_pistons_{i}'] = f'fpcf{i}.out_pistons'
            st.append(f'est{i}-fpcf{i}.out_pistons')
    else:
        st += ['est1-liftestimator1.out_pistons', 'est2-liftestimator2.out_pistons']
    if CTRL.startswith('new'):
        for k in ('aPhaseUnwrapper0', 'aIntegrator0', 'aIntegrator1', 'aBaseOperation1', 'aScheduleGenerator0'):
            c.pop(k, None)
        src = 'fpcf' if name == 'fpcf' else 'liftestimator'
        c['petal_ctrl'] = {'class': 'PetalController', 'lambda_1': 1150.0, 'lambda_2': 1255.0,
                           'inputs': {'in_pistons_1': f'{src}1.out_pistons', 'in_pistons_2': f'{src}2.out_pistons'}}
        if CTRL == 'new2':
            c['petal_ctrl'].update({'gain_small': 0.8, 'big': 1500.0})
        if CTRL.startswith('new3'):                   # new3_<strong_tol>: confirm only marginal-agreement jumps
            c['petal_ctrl'].update({'gain_small': 0.8, 'big': 1500.0, 'strong_tol': float(CTRL.split('_')[1])})
        c['aDM0']['inputs']['in_command'] = 'petal_ctrl.out_comm'
        st = [x for x in st if not x.startswith('unw')] + ['ctrl-petal_ctrl.out_comm', 'flag-petal_ctrl.out_flag']
    if name == 'open':
        c['prop']['inputs']['common_layer_list'] = [x for x in c['prop']['inputs']['common_layer_list']
                                                    if not x.startswith('aDM0')]
    c['data_store']['inputs']['input_list'] = st
    yaml.safe_dump(c, open(f'fpcf/cl_{name}_{TAG}.yml', 'w'), sort_keys=False)
print('written', TAG)
