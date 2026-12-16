"""Smooth-plate versions of the plate runs (run from ~/andes_run): python fpcf/make_smooth_runs.py
<name>_plate.yml -> <name>_smooth.yml with only the plate changed: Layer plate_evenZ -> plate_smooth (the
continuity-regularised free-form plate, make_smooth_plate.py), the same plate in LiftPlate, the closed-form constants
from its own calibration run (models_smooth.pkl), outputs in output/<name>_smooth/. Same seeds and histories."""
NAMES = ['fpcf_calib', 'fpcf_open_m8', 'fpcf_open_m14'] + [f'cl_{e}_ej{n}' for e in ('lift', 'fpcf') for n in (1, 2, 5)]
for name in NAMES:
    s = open(f'fpcf/{name}_plate.yml').read()
    n_tag, n_out = s.count('tag: plate_evenZ'), s.count(f'/{name}_plate/')
    assert n_tag == 1 and n_out == 1, (name, n_tag, n_out)
    s = s.replace('plate_evenZ', 'plate_smooth').replace(f'/{name}_plate/', f'/{name}_smooth/')
    s = s.replace('models_plate.pkl', 'models_smooth.pkl')
    assert 'evenZ' not in s and f'/{name}_plate/' not in s and 'models_plate' not in s
    open(f'fpcf/{name}_smooth.yml', 'w').write(s)
    print(f'wrote fpcf/{name}_smooth.yml')
