#!/usr/bin/env python
"""Run ONE closed-loop case for the deck's figures, in its own process.

Separate processes keep the GPU memory clean between cases (running several main_simul
calls in one interpreter accumulated memory until the third history run crashed).

    SPECULA_CPU=0 python tools/andes/run_one_fig_case.py --case tl_atmo
    cases: tl_atmo (0.8"), tl_postao (0.0"), hist1, hist2, hist5
"""
import argparse
import copy
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import specula
specula.init(0)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import piston_gate
from iteras.data_objects.time_history import TimeHistory

CPU = os.environ.get('SPECULA_CPU', '1') == '1'
CFG = 'config/ANDES/andes_pl_piston_pyr_iir.yml'
GATE = 50
TL_STEPS, TL_EJECT_MS, TL_AMP = 150, 160.0, -1600.0
PH_STEPS, PH_FIRST, PH_SPACING = 111, 52, 15

ap = argparse.ArgumentParser()
ap.add_argument('--case', required=True,
                choices=('tl_atmo', 'tl_postao', 'hist1', 'hist2', 'hist5'))
args = ap.parse_args()

cfg = yaml.safe_load(open(CFG))
step_ms = cfg['main']['time_step'] * 1e3
p = copy.deepcopy(cfg)

if args.case.startswith('tl_'):
    hist = np.zeros((TL_STEPS, 10), float)
    hist[int(TL_EJECT_MS / step_ms):, 0] = TL_AMP
    tag = 'tl_figs'
    steps = TL_STEPS
    store = './output/fig_tl_atmo' if args.case == 'tl_atmo' else './output/fig_tl_postao'
    seeing = 0.8 if args.case == 'tl_atmo' else 0.0
else:
    n = int(args.case[-1])
    hist = np.zeros((PH_STEPS, 10), float)
    cur = np.zeros(5)
    for s in range(PH_STEPS):
        if s >= PH_FIRST and (s - PH_FIRST) % PH_SPACING == 0:
            cur = np.zeros(5)
            cur[:n] = np.random.default_rng(s + n).uniform(-9600, 9600, n)
        hist[s, :5] = cur
    tag = f'tl_hist{n}'
    steps = PH_STEPS
    store = f'./output/fig_hist{n}'
    seeing = 0.8

path = f'calib/time_hist/{tag}.fits'
if os.path.exists(path):
    os.remove(path)
TimeHistory(hist, target_device_idx=-1).save(path)
p['disturbance_hist'] = {'class': 'TimeHistory', 'tag': tag}
p['disturbance_petals'] = {'class': 'TimeHistoryGenerator', 'time_hist_ref': 'disturbance_hist'}
p['seeing'] = {'class': 'WaveGenerator', 'constant': seeing}
p['main']['total_time'] = steps * cfg['main']['time_step']
p['integrator']['int_gain'] = [float(os.environ.get('PL_PISTON_GAIN', '0.2'))]
if not args.case.startswith('tl_'):
    # the unwrap must span the random ejections, as run_ejection_history.py does
    p['pl_unwrap']['pspan'] = 1.1 * 9600.0
p['data_store']['store_dir'] = store
p = piston_gate.maybe_apply(p, steps)
yaml.safe_dump(p, open(f'ptmp_{args.case}.yml', 'w'))
print(f'=== {args.case}: {steps} steps, seeing {seeing}, store {store} ===', flush=True)
specula.main_simul([f'ptmp_{args.case}.yml'], cpu=CPU, no_speed_report=True, log_level='ERROR')
os.remove(f'ptmp_{args.case}.yml')
print('done', args.case)
