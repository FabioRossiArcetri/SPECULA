"""Plate versions of the closed-loop runs (run from ~/andes_run): python fpcf/make_plate_closed.py
cl_<est>_<tag>.yml -> cl_<est>_<tag>_plate.yml with only the LIFT-branch diversity changed (see make_plate_runs.py):
the even Zernike plate as a static Layer, LiftPlate for LIFT, models_plate.pkl for the closed form.
Same seeds, disturbance histories, AO loop and petal controllers as the defocus runs."""
import yaml

src =open('fpcf/make_plate_runs.py').read().split('\nfor name in')[0]   # reuse to_plate() without its main loop
ns = {}
exec(src, ns)
to_plate = ns['to_plate']

for name in ('cl_fpcf_sq30', 'cl_lift_sq30', 'cl_fpcf_rnd3o', 'cl_lift_rnd3o', 'cl_lift_rnd3t'):
    cfg = yaml.safe_load(open(f'fpcf/{name}.yml'))
    out = to_plate(cfg, name)
    for k in ('fpcf1', 'fpcf2'):
        if k in out:
            assert out[k]['model_file'] == 'fpcf/models.pkl', out[k]['model_file']
            out[k]['model_file'] = 'fpcf/models_plate.pkl'
    yaml.safe_dump(out, open(f'fpcf/{name}_plate.yml', 'w'), sort_keys=False)
    print(f'wrote fpcf/{name}_plate.yml')
