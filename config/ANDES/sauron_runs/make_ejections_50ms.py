"""Ejection schedules for the history slide, one event every 50 ms (25 steps of 2 ms).

Same protocol as make_ejections.py otherwise: random ejections uniform in +-9600 nm (+-8 lambda at
1200 nm), 1, 2 and 5 petals driven (seeds 1, 2, 3), the first at step 150 (300 ms, after the M4
loop and the gated piston loop have converged), 600 steps = 1.2 s -> 18 ejections.
Also writes the 600-step piston gate (gain_mod 0 until step 100 = 200 ms).
"""
import os
import sys

import numpy as np

sys.path.insert(0, '/home/frossi/andes_run')
import specula
specula.init(0)
from iteras.data_objects.time_history import TimeHistory

N_MODES, SPAN_NM, FIRST, SPACING, STEPS, GATE = 10, 9600.0, 150, 25, 600, 100
OUT = '/home/frossi/andes_run/calib_sauron/time_hist'


def save(hist, tag):
    path = os.path.join(OUT, tag + '.fits')
    if os.path.exists(path):
        os.remove(path)
    TimeHistory(hist, target_device_idx=-1).save(path)


for n, seed in ((1, 1), (2, 2), (5, 3)):
    rng = np.random.default_rng(seed)
    hist = np.zeros((STEPS, N_MODES))
    events = list(range(FIRST, STEPS - 1, SPACING))
    cur = np.zeros(5)
    for step in range(STEPS):
        if step in events:
            cur = np.zeros(5)
            cur[:n] = rng.uniform(-SPAN_NM, SPAN_NM, n)
        hist[step, :5] = cur
    save(hist, f'pl19_1200_eject{n}_seed{seed}_50ms')
    print(f'eject{n}: {len(events)} ejections, every {SPACING * 2} ms from {FIRST * 2} ms')
gate = np.zeros((STEPS, 5))
gate[GATE:] = 1.0
save(gate, f'pl19_1200_piston_gate_{GATE}_{STEPS}')
print(f'gate: open until step {GATE}, {STEPS} steps')
