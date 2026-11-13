"""Two controller variants that the earlier probe did not reach: gain 0.6.

Runs the deck's own configuration with gain 0.6 (delay 1 and delay 0), 120 steps,
and prints the converged AO residual and Strehl of each. Temporary configs only.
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

VARIANTS = {'delay1_g06': {'delay': 1, 'int_gain': [0.6]},
            'delay0_g06': {'delay': 0, 'int_gain': [0.6]}}

base = yaml.safe_load(open(BASE))
os.makedirs('logs/cal', exist_ok=True)
env = dict(os.environ, PYTHONPATH=ROOT, SPECULA_CPU='1')

for name, ctrl in VARIANTS.items():
    cfg = copy.deepcopy(base)
    cfg['control_ho'].update(ctrl)
    tmp = f'ptmp_{name}.yml'
    yaml.safe_dump(cfg, open(tmp, 'w'))
    log = f'logs/cal/{name}.log'
    print(f'=== {name} ===', flush=True)
    with open(log, 'w') as fh:
        subprocess.run([PY, 'tools/andes/measure_scenarios.py', '--config', tmp,
                        '--seeing', '0.8', '--steps', '120', '--scenario', 'closed'],
                       stdout=fh, stderr=subprocess.STDOUT,
                       env=dict(env, SPECULA_OUT_SUFFIX='_cal' + name), check=False)
    text = io.open(log, encoding='utf-8', errors='replace').read()
    keep = [ln.strip() for ln in text.splitlines()
            if any(k in ln for k in ('AO residual', 'Strehl', 'residual pistons',
                                     'throughput', 'unwrapped error'))]
    print('\n'.join('  ' + ln for ln in keep), flush=True)
    os.remove(tmp)
