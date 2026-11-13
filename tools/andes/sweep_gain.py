"""Gain sweep for the pyramid high-order loop: where does the residual-vs-Strehl
trade-off sit?

Runs the deck's configuration with different integrator gains at delay 1, 80 steps
(enough: the high-order loop converges in ~50 steps and the piston gate opens at
100 ms = step 50), and prints both metrics for each. Temporary configs only; the
existing configuration and calibrations are not touched.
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
STEPS = 80

GAINS = (0.30, 0.50, 0.55)

base = yaml.safe_load(open(BASE))
os.makedirs('logs/cal', exist_ok=True)
env = dict(os.environ, PYTHONPATH=ROOT, SPECULA_CPU='1')
rows = []

for gain in GAINS:
    name = f'g{int(round(gain * 100)):03d}'
    cfg = copy.deepcopy(base)
    cfg['control_ho'].update({'int_gain': [gain], 'delay': 1})
    tmp = f'ptmp_{name}.yml'
    yaml.safe_dump(cfg, open(tmp, 'w'))
    log = f'logs/cal/{name}.log'
    with open(log, 'w') as fh:
        subprocess.run([PY, 'tools/andes/measure_scenarios.py', '--config', tmp,
                        '--seeing', '0.8', '--steps', str(STEPS), '--scenario', 'closed'],
                       stdout=fh, stderr=subprocess.STDOUT,
                       env=dict(env, SPECULA_OUT_SUFFIX='_cal' + name), check=False)
    text = io.open(log, encoding='utf-8', errors='replace').read()
    ao = sr = None
    for ln in text.splitlines():
        if 'AO residual' in ln:
            ao = float(ln.split()[2])
        elif 'Strehl' in ln and 'spread' in ln:
            sr = float(ln.split()[1])
    rows.append((gain, ao, sr))
    print(f'gain {gain:.2f}: AO residual {ao} nm, Strehl {sr}', flush=True)
    os.remove(tmp)

print('\nsummary (80 steps, delay 1, 0.8\"):')
for gain, ao, sr in rows:
    print(f'  gain {gain:.2f}   AO {ao if ao else float("nan"):6.1f} nm   Strehl {sr if sr else float("nan"):.4f}')
