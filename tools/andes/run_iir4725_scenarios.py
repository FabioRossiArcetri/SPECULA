"""Run the closed-loop scenarios on the 4725-mode configuration, on the GPU.

Uses config/ANDES/andes_pl_piston_pyr_iir4725.yml (all KL modes of the DM, ANDES SCAO
controller) with the reconstructor from calib_pl_pyr_rec_4725.yml. 0.8" and 0.6", 120 steps,
piston loop gated at 100 ms, last 10 steps averaged -- the same protocol as the deck's numbers.
"""
import io
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
PY = sys.executable
CFG = 'config/ANDES/andes_pl_piston_pyr_iir4725.yml'

LABELS = {'AO residual': 'ao', 'Strehl': 'sr', 'residual pistons': 'pist',
          'throughput': 'thr', 'unwrapped error': 'unw', 'per-lambda error': 'pl'}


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


os.makedirs('logs/cal', exist_ok=True)
rows = []
for seeing in ('0.8', '0.6'):
    name = f'iir4725_{seeing.replace(".", "")}'
    log = f'logs/cal/{name}.log'
    print(f'=== 4725 modes, ANDES controller, seeing {seeing}", closed loop ===', flush=True)
    env = dict(os.environ, PYTHONPATH=ROOT, SPECULA_CPU='0', PL_PISTON_GATE_STEP='50',
               SPECULA_OUT_SUFFIX='_cal' + name)
    with open(log, 'w') as fh:
        subprocess.run([PY, 'tools/andes/measure_scenarios.py', '--config', CFG,
                        '--seeing', seeing, '--steps', '120', '--scenario', 'closed'],
                       stdout=fh, stderr=subprocess.STDOUT, env=env, check=False)
    got = parse(io.open(log, encoding='utf-8', errors='replace').read())
    rows.append((seeing, got))
    print('  ' + ', '.join(f'{k}={v}' for k, v in got.items()), flush=True)

print('\n4725 modes, ANDES controller:')
print('  seeing   AO resid   Strehl   pistons   thru    per-lambda  unwrapped')
for seeing, g in rows:
    print(f'  {seeing}"     {g.get("ao","-"):>8s} {g.get("sr","-"):>8s} '
          f'{g.get("pist","-"):>7s} {g.get("thr","-"):>6s} {g.get("pl","-"):>9s} '
          f'{g.get("unw","-"):>9s}')
