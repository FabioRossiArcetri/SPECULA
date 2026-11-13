"""The ANDES production control strategy, applied to our loop.

config/ANDES/params_andes.yml uses an IirFilter whose temporal_filter has six mode groups
with leaky integrators:

    ordnum/ordden [3,2,2,2,2,2]
    num [[0.19125,-0.65,0.5], [0,0.5,0], [0,0.5,0], [0,0.5,0], [0,0.5,0], [0,0.5,0]]
    den [[0.995,-1.995,1.0], [-1,1,0], [-0.99,1,0], [-0.98,1,0], [-0.95,1,0], [-0.9,1,0]]
    n_modes [2, 98, 900, 1000, 1000, 1000]        = 4000

4000 is exactly the number of KL modes our high-order DM loop controls, so the coefficients
apply unchanged (the first two modes are the tip-tilt group in ANDES and the lowest KL modes
here). Delay 2, as in ANDES. Compared with the deck's single integrator (204 nm / Strehl 0.595).
Temporary config only.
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

NUM = [[0.19125, -0.65, 0.5], [0.0, 0.50, 0.0], [0.0, 0.50, 0.0],
       [0.0, 0.50, 0.0], [0.0, 0.50, 0.0], [0.0, 0.50, 0.0]]
DEN = [[0.995, -1.995, 1.0], [-1.0, 1.0, 0.0], [-0.99, 1.0, 0.0],
       [-0.98, 1.0, 0.0], [-0.95, 1.0, 0.0], [-0.9, 1.0, 0.0]]
NMODES = [2, 98, 900, 1000, 1000, 1000]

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


cfg = copy.deepcopy(yaml.safe_load(open(BASE)))
cfg['temporal_ho'] = {'class': 'IirFilterData', 'ordnum': [3, 2, 2, 2, 2, 2],
                      'ordden': [3, 2, 2, 2, 2, 2],
                      'num': NUM, 'den': DEN, 'n_modes': NMODES}
cfg['control_ho'] = {'class': 'IirFilter', 'delay': 2,
                     'iir_filter_data_ref': 'temporal_ho',
                     'inputs': {'delta_comm': 'modalrec.out_modes'},
                     'outputs': ['out_comm']}
tmp = 'ptmp_andes_iir.yml'
yaml.safe_dump(cfg, open(tmp, 'w'))

os.makedirs('logs/cal', exist_ok=True)
log = 'logs/cal/ANDES_iir.log'
env = dict(os.environ, PYTHONPATH=ROOT, SPECULA_CPU='1', PL_PISTON_GATE_STEP='50',
           SPECULA_OUT_SUFFIX='_calANDES_iir')
print('=== ANDES production IIR (6 groups, delay 2, 120 steps) ===', flush=True)
with open(log, 'w') as fh:
    subprocess.run([PY, 'tools/andes/measure_scenarios.py', '--config', tmp,
                    '--seeing', '0.8', '--steps', '120', '--scenario', 'closed'],
                   stdout=fh, stderr=subprocess.STDOUT, env=env, check=False)
got = parse(io.open(log, encoding='utf-8', errors='replace').read())
print('  ' + ', '.join(f'{k}={v}' for k, v in got.items()), flush=True)
os.remove(tmp)
