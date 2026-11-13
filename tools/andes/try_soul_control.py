"""SOUL's control strategy applied to the ANDES pyramid + lantern loop.

SOUL (config/SOUL/params_pyr_soul.yml) does not use one gain for all modes: it splits the
KL modes into groups, each with its own integrator gain *and* forgetting factor, so the low
orders keep bandwidth while the high orders are filtered:

    int_gain [0.55, 0.45, 0.40, 0.35]   ff [1.0, 0.999996, 0.999365, 0.977895]
    n_modes  [30,   70,   100,  300]    (500 modes in total)

Here the same coefficients are mapped onto the 4000 KL modes of the high-order DM, keeping
SOUL's proportions (6 / 14 / 20 / 60 %), and compared with the deck's single integrator
(gain 0.4, no forgetting factor). Same 120 steps, piston loop gated at 100 ms.
Temporary configs only.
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

SOUL_GAINS = [0.55, 0.45, 0.40, 0.35]
SOUL_FF = [1.0, 0.999996, 0.999365, 0.977895]
SOUL_FRACTIONS = [0.06, 0.14, 0.20, 0.60]

NMODES = 4000
GROUPS = [int(round(f * NMODES)) for f in SOUL_FRACTIONS]
GROUPS[-1] = NMODES - sum(GROUPS[:-1])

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


base = yaml.safe_load(open(BASE))
os.makedirs('logs/cal', exist_ok=True)

for name, delay in (('SOUL_d1', 1), ('SOUL_d2', 2)):
    cfg = copy.deepcopy(base)
    cfg['control_ho'] = {'class': 'Integrator', 'delay': delay,
                         'int_gain': SOUL_GAINS, 'ff': SOUL_FF, 'n_modes': GROUPS,
                         'inputs': {'delta_comm': 'modalrec.out_modes'},
                         'outputs': ['out_comm']}
    tmp = f'ptmp_{name}.yml'
    yaml.safe_dump(cfg, open(tmp, 'w'))
    log = f'logs/cal/{name}.log'
    print(f'=== {name}: groups {GROUPS}, gains {SOUL_GAINS}, ff {SOUL_FF}, delay {delay} ===',
          flush=True)
    env = dict(os.environ, PYTHONPATH=ROOT, SPECULA_CPU='1', PL_PISTON_GATE_STEP='50',
               SPECULA_OUT_SUFFIX='_cal' + name)
    with open(log, 'w') as fh:
        subprocess.run([PY, 'tools/andes/measure_scenarios.py', '--config', tmp,
                        '--seeing', '0.8', '--steps', '120', '--scenario', 'closed'],
                       stdout=fh, stderr=subprocess.STDOUT, env=env, check=False)
    got = parse(io.open(log, encoding='utf-8', errors='replace').read())
    print('  ' + ', '.join(f'{k}={v}' for k, v in got.items()), flush=True)
    os.remove(tmp)
