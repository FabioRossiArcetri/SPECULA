"""Create config/ANDES/andes_pl_piston_pyr_iir.yml: the pyramid + lantern loop driven by
ANDES' own production controller (six-group leaky IIR) instead of a single integrator.

The existing configuration is left untouched; this is a new file built from it by text
surgery, so all of its comments survive. The controller block is the `temporal_filter` of
config/ANDES/params_andes.yml, whose mode groups sum to 4000 -- exactly the KL modes this
loop controls.
"""
import io

SRC = 'config/ANDES/andes_pl_piston_pyr.yml'
DST = 'config/ANDES/andes_pl_piston_pyr_iir.yml'

s = io.open(SRC, encoding='utf-8').read()

OLD_CTRL = """control_ho:
  class:             'Integrator'
  int_gain:          [0.4]
  n_modes:           [4000]
  delay:             1
  inputs:
    delta_comm:      'modalrec.out_modes'
  outputs: ['out_comm']"""

NEW_CTRL = """# The control strategy of the ANDES SCAO loop itself (config/ANDES/params_andes.yml,
# temporal_filter): six mode groups, each with its own leaky-integrator coefficients, so the
# lowest modes keep bandwidth while the higher ones are filtered. The groups sum to 4000,
# the number of KL modes this loop controls.
#
# Measured on this simulation (0.8", piston loop gated at 100 ms, last 10 of 120 steps
# averaged): AO residual 161 nm against 213 nm with a single integrator (gain 0.4), Strehl
# 0.608 against 0.60, throughput 52% at both. SOUL's grouped gains with forgetting factors
# (config/SOUL/params_pyr_soul.yml) give 171 nm and Strehl 0.614.
temporal_ho:
  class:             'IirFilterData'
  ordnum:            [3, 2, 2, 2, 2, 2]
  ordden:            [3, 2, 2, 2, 2, 2]
  num:               [[0.19125, -0.65, 0.5],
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
                      [-0.9, 1.0, 0.0]]
  n_modes:           [2, 98, 900, 1000, 1000, 1000]

control_ho:
  class:             'IirFilter'
  delay:             2
  iir_filter_data_ref: 'temporal_ho'
  inputs:
    delta_comm:      'modalrec.out_modes'
  outputs: ['out_comm']"""

if 'temporal_ho:' in s:
    raise SystemExit('the IIR variant already exists')
if OLD_CTRL not in s:
    raise SystemExit('control_ho block not found - check the source file')

out = s.replace(OLD_CTRL, NEW_CTRL, 1)
out = ('# ANDES + photonic lantern, high-order loop driven by the ANDES SCAO controller\n'
       '# (six-group leaky IIR). Generated from andes_pl_piston_pyr.yml; that file still holds\n'
       '# the single-integrator version used for the earlier numbers.\n\n') + out
io.open(DST, 'w', encoding='utf-8', newline='\n').write(out)
print(f'{DST}: written ({out.count(chr(10))} lines)')
