"""Piston-loop gate for the sauron timeline runs: the integrator's gain_mod is 0 until the M4 loop has
converged (step GATE = 200 ms), 1 afterwards. Written as a TimeHistory for TimeHistoryGenerator."""
import os
import sys

import numpy as np

sys.path.insert(0, '/home/frossi/andes_run')
import specula
specula.init(0)
from iteras.data_objects.time_history import TimeHistory

STEPS, GATE = 500, 100                        # 1.0 s of 2 ms steps; open at 200 ms
hist = np.zeros((STEPS, 5))
hist[GATE:] = 1.0
path = f'/home/frossi/andes_run/calib_sauron/time_hist/pl19_1200_piston_gate_{GATE}.fits'
if os.path.exists(path):
    os.remove(path)
TimeHistory(hist, target_device_idx=-1).save(path)
print(f'gate: piston loop open (gain_mod 0) until step {GATE} ({2 * GATE} ms), closed after; {STEPS} steps')
