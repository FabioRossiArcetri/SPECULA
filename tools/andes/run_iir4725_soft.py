"""4725 modes, but with the extra 725 modes strongly suppressed in the controller.

The 869 nm residual of the first 4725-mode run is suspicious: the extra modes are the ones
the condition cut removed, and I had given them a leaky integrator with DC gain 5. Here the
last group gets a low gain and a much shorter leak (DC gain 0.04), so those modes are only
weakly driven. Everything else is identical (same IM and reconstructor, ANDES controller,
120 steps, piston gate at 100 ms, 0.8").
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
PY = sys.executable
SRC = 'config/ANDES/andes_pl_piston_pyr_iir4725.yml'
DST = 'config/ANDES/andes_pl_piston_pyr_iir4725_soft.yml'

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


cfg = copy.deepcopy(yaml.safe_load(open(SRC)))
t = cfg['temporal_ho']
t['num'][6] = [0.0, 0.02, 0.0]      # low gain on the extra modes
t['den'][6] = [-0.5, 1.0, 0.0]      # DC gain 0.04 instead of 5
yaml.safe_dump(cfg, open(DST, 'w'))
print('config written:', DST, '| 7th group num', t['num'][6], 'den', t['den'][6])

log = 'logs/cal/iir4725_soft_08.log'
env = dict(os.environ, PYTHONPATH=ROOT, SPECULA_CPU='0', PL_PISTON_GATE_STEP='50',
           SPECULA_OUT_SUFFIX='_caliir4725_soft')
print('=== 4725 modes, extra 725 suppressed, 0.8" ===', flush=True)
with open(log, 'w') as fh:
    subprocess.run([PY, 'tools/andes/measure_scenarios.py', '--config', DST,
                    '--seeing', '0.8', '--steps', '120', '--scenario', 'closed'],
                   stdout=fh, stderr=subprocess.STDOUT, env=env, check=False)
got = parse(io.open(log, encoding='utf-8', errors='replace').read())
print('  ' + ', '.join(f'{k}={v}' for k, v in got.items()), flush=True)
