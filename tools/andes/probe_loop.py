"""Probe where the 213 nm ANDES residual comes from: DM fitting, or loop bandwidth.

Runs the SAME configuration and calibration with three controller settings, 120 steps
(the length the deck's numbers use, so the piston gate at 100 ms is active), and prints
the AO residual and Strehl of each. Nothing is written over the existing configuration:
each variant is a temporary copy.
"""
import copy
import io
import os
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
BASE = 'config/ANDES/andes_pl_piston_pyr.yml'
PY = sys.executable

VARIANTS = {
    'base_g04_d1': {},
    'delay0_g04': {'control_ho': {'delay': 0}},
    'delay1_g06': {'control_ho': {'int_gain': [0.6]}},
    'delay0_g06': {'control_ho': {'delay': 0, 'int_gain': [0.6]}},
}

base = yaml.safe_load(open(BASE))
os.makedirs('logs/cal', exist_ok=True)
env = dict(os.environ, PYTHONPATH=ROOT)

for name, patch in VARIANTS.items():
    cfg = copy.deepcopy(base)
    for block, values in patch.items():
        cfg[block].update(values)
    tmp = f'ptmp_{name}.yml'
    yaml.safe_dump(cfg, open(tmp, 'w'))
    suffix = '_cal' + name
    log = f'logs/cal/{name}.log'
    print(f'=== {name} ===', flush=True)
    with open(log, 'w') as fh:
        subprocess.run([PY, 'tools/andes/measure_scenarios.py', '--config', tmp,
                        '--seeing', '0.8', '--steps', '120', '--scenario', 'closed'],
                       stdout=fh, stderr=subprocess.STDOUT,
                       env=dict(env, SPECULA_OUT_SUFFIX=suffix), check=False)
    text = io.open(log, encoding='utf-8', errors='replace').read()
    keep = [ln.strip() for ln in text.splitlines()
            if any(k in ln for k in ('AO residual', 'Strehl', 'residual pistons',
                                     'throughput', 'unwrapped error', 'per-lambda'))]
    print('\n'.join('  ' + ln for ln in keep), flush=True)
    os.remove(tmp)
