"""Plate versions of the sauron FPCF runs (run from ~/andes_run): python fpcf/make_plate_runs.py

Each config is the defocus config with only the LIFT-branch diversity changed:
  static_aber_LIFT: Zernike DM with 330 nm focus  ->  Layer plate_evenZ (even Zernike plate, ANDES mag-16 optimum)
  liftestimator1/2: Lift (ref_zern_amp focus)      ->  fpcf_e2e.LiftPlate (same plate as reference phase)
Root ./calib_plate = links to ./calib_fpcf plus layers/plate_evenZ.*; outputs go to output/<name>_plate/.
Same seeds, same injection history and same AO loop as the defocus runs, so the two are compared image by image.
"""
import copy
import yaml

PLATE_NPY = 'calib_plate/layers/plate_evenZ_nm.npy'


def to_plate(cfg, name):
    cfg = copy.deepcopy(cfg)
    cfg['main']['root_dir'] = './calib_plate'
    cfg['main']['add_modules'] = ['fpcf_e2e']
    cfg.pop('static_disturbance', None)
    cfg['static_aber_LIFT'] = {'class': 'Layer', 'tag': 'plate_evenZ'}
    n = 0
    for key in ('aElectricFieldCombinator0', 'comb'):
        if key in cfg and cfg[key]['inputs'].get('in_ef2') == 'static_aber_LIFT.out_layer':
            cfg[key]['inputs']['in_ef2'] = 'static_aber_LIFT'
            n += 1
    assert n == 1, 'LIFT-branch combinator not found'
    for i in (1, 2):
        k = f'liftestimator{i}'
        if k in cfg:
            cfg[k]['class'] = 'LiftPlate'
            cfg[k]['ref_zern_amp'] = [0, 0, 0]
            cfg[k]['plate_file'] = PLATE_NPY
    cfg['data_store']['store_dir'] = f'./output/{name}_plate/'
    return cfg


for name in ('fpcf_calib', 'fpcf_open_m8', 'fpcf_open_m14'):
    cfg = yaml.safe_load(open(f'fpcf/{name}.yml'))
    out = to_plate(cfg, name)
    yaml.safe_dump(out, open(f'fpcf/{name}_plate.yml', 'w'), sort_keys=False)
    print(f'wrote fpcf/{name}_plate.yml')
