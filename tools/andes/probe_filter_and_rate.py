"""A and B for the pyramid loop: leaky filter, 1 kHz rate, and both.

Baseline already measured with the piston gate at 100 ms (204.3 nm, Strehl 0.5953), so
this runs only the three variants. Temporary configs only.
"""
import copy
import io
import os
import re
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
BASE = 'config/ANDES/andes_pl_piston_pyr.yml'
PY = sys.executable

IIR_DATA = {'class': 'IirFilterData', 'ordnum': [2], 'ordden': [2],
            'num': [[0.0, 0.4, 0.0]], 'den': [[-0.99, 1.0, 0.0]], 'n_modes': [4000]}

LABELS = {'AO residual': 'ao', 'Strehl': 'sr', 'residual pistons': 'pist',
          'throughput': 'thr', 'unwrapped error': 'unw'}


def parse(text):
    got = {}
    for ln in text.splitlines():
        ln = ln.strip()
        for label, key in LABELS.items():
            if ln.startswith(label):
                nums = re.findall(r'-?\d+\.?\d*', ln[len(label):])
                if nums:
                    got[key] = nums[0]
    return got


RUNS = {'A_iir': dict(steps=120, iir=True, fast=False),
        'B_1khz': dict(steps=180, iir=False, fast=True),
        'AB': dict(steps=180, iir=True, fast=True)}

base = yaml.safe_load(open(BASE))
os.makedirs('logs/cal', exist_ok=True)
rows = []

for name, spec in RUNS.items():
    cfg = copy.deepcopy(base)
    if spec['fast']:
        cfg['main']['time_step'] = 0.001
        cfg['detector']['dt'] = 0.001
        cfg['integrator']['int_gain'] = [0.25]
    if spec['iir']:
        cfg['temporal_ho'] = copy.deepcopy(IIR_DATA)
        cfg['control_ho'] = {'class': 'IirFilter', 'delay': 1,
                             'iir_filter_data_ref': 'temporal_ho',
                             'inputs': {'delta_comm': 'modalrec.out_modes'},
                             'outputs': ['out_comm']}
    tmp = f'ptmp_{name}.yml'
    yaml.safe_dump(cfg, open(tmp, 'w'))
    gate = 100 if spec['fast'] else 50
    log = f'logs/cal/{name}.log'
    print(f'=== {name}: {spec["steps"]} steps, piston gate at step {gate} ===', flush=True)
    env = dict(os.environ, PYTHONPATH=ROOT, SPECULA_CPU='1',
               PL_PISTON_GATE_STEP=str(gate), SPECULA_OUT_SUFFIX='_cal' + name)
    with open(log, 'w') as fh:
        subprocess.run([PY, 'tools/andes/measure_scenarios.py', '--config', tmp,
                        '--seeing', '0.8', '--steps', str(spec['steps']),
                        '--scenario', 'closed'],
                       stdout=fh, stderr=subprocess.STDOUT, env=env, check=False)
    got = parse(io.open(log, encoding='utf-8', errors='replace').read())
    rows.append((name, got))
    print('  ' + ', '.join(f'{k}={v}' for k, v in got.items()), flush=True)
    os.remove(tmp)

print('\nrun          AO resid   Strehl   pistons   thru     unwrap')
base_row = {'ao': '204.3', 'sr': '0.5953', 'pist': '?', 'thr': '?', 'unw': '?'}
for name, g in [('base_gate', base_row)] + rows:
    print(f'  {name:12s} {g.get("ao","-"):>8s} {g.get("sr","-"):>8s} '
          f'{g.get("pist","-"):>9s} {g.get("thr","-"):>6s} {g.get("unw","-"):>7s}')
