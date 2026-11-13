"""config/ANDES/andes_pl_piston_pyr_iir4725.yml: the loop on the full 4725-mode KL basis of the
high-order DM, driven by the ANDES SCAO controller (leaky IIR, seven mode groups summing 4725).

Built from andes_pl_piston_pyr.yml by text surgery so its comments survive. The 4000-mode
configurations and calibrations are untouched. Requires the calibration produced by
calib_pl_pyr_rec_4725.yml (tags pl19_1200_pyr_kl4725_im / _rec).
"""
import io

SRC = 'config/ANDES/andes_pl_piston_pyr.yml'
DST = 'config/ANDES/andes_pl_piston_pyr_iir4725.yml'

s = io.open(SRC, encoding='utf-8').read()

REPL = [
    ("recmat_object:     'pl19_1200_pyr_kl4000_rec'",
     "recmat_object:     'pl19_1200_pyr_kl4725_rec'"),
    ("nmodes:            4000                   # exactly the calibrated modes of the pyramid loop",
     "nmodes:            4725                   # all the KL modes of the DM (4932 actuators, cut at 1e4)"),
]

OLD_CTRL = """control_ho:
  class:             'Integrator'
  int_gain:          [0.4]
  n_modes:           [4000]
  delay:             1
  inputs:
    delta_comm:      'modalrec.out_modes'
  outputs: ['out_comm']"""

NEW_CTRL = """# ANDES' own SCAO controller (config/ANDES/params_andes.yml, temporal_filter): seven mode
# groups with leaky-integrator coefficients, summing to the 4725 modes of the loop.
temporal_ho:
  class:             'IirFilterData'
  ordnum:            [3, 2, 2, 2, 2, 2, 2]
  ordden:            [3, 2, 2, 2, 2, 2, 2]
  num:               [[0.19125, -0.65, 0.5],
                      [0.0, 0.50, 0.0],
                      [0.0, 0.50, 0.0],
                      [0.0, 0.50, 0.0],
                      [0.0, 0.50, 0.0],
                      [0.0, 0.50, 0.0],
                      [0.0, 0.50, 0.0]]
  den:               [[0.995, -1.995, 1.0],
                      [-1.0, 1.0, 0.0],
                      [-0.99, 1.0, 0.0],
                      [-0.98, 1.0, 0.0],
                      [-0.95, 1.0, 0.0],
                      [-0.9, 1.0, 0.0],
                      [-0.9, 1.0, 0.0]]
  n_modes:           [2, 98, 900, 1000, 1000, 1000, 725]

control_ho:
  class:             'IirFilter'
  delay:             2
  iir_filter_data_ref: 'temporal_ho'
  inputs:
    delta_comm:      'modalrec.out_modes'
  outputs: ['out_comm']"""

for old, new in REPL:
    if old not in s:
        raise SystemExit(f'not found: {old[:50]}')
    s = s.replace(old, new, 1)

if OLD_CTRL not in s:
    raise SystemExit('control_ho block not found')
s = s.replace(OLD_CTRL, NEW_CTRL, 1)

header = ('# ANDES + photonic lantern: high-order loop on all 4725 KL modes of the DM, with the\n'
          '# ANDES SCAO controller (seven-group leaky IIR). Generated from andes_pl_piston_pyr.yml;\n'
          '# needs calib/rec/pl19_1200_pyr_kl4725_rec from calib_pl_pyr_rec_4725.yml.\n\n')
io.open(DST, 'w', encoding='utf-8', newline='\n').write(header + s)
print(f'{DST}: written')
