"""Add 1 e- read noise to the two petal cameras of the FPCF end-to-end configs, give each camera its own photon and
read-noise seeds, and tell the in-simulation estimators (LIFT, closed form) the read noise.
Run from ~/andes_run:  python fpcf/patch_ron.py name1 name2 ...   (edits fpcf/<name>.yml in place; idempotent)"""
import sys
import yaml

RON = 1.0
SEEDS = {'detector1': dict(photon_seed=2, readout_seed=12), 'detector2': dict(photon_seed=3, readout_seed=13)}


def patch(path):
    lines = open(path).read().split('\n')
    out, block = [], None
    for ln in lines:
        if ln and not ln.startswith(' ') and ln.endswith(':'):
            block = ln[:-1]
        if block in SEEDS and ln.strip().startswith(('readout_level:', 'readout_seed:')):
            continue                                          # re-written below
        if block in SEEDS and ln.strip().startswith('photon_seed:'):
            ln = f"  photon_seed: {SEEDS[block]['photon_seed']}"
        if block in SEEDS and ln.strip() == 'readout_noise: true':
            out += [ln, f'  readout_level: {RON}', f"  readout_seed: {SEEDS[block]['readout_seed']}"]
            continue
        out.append(ln)
    cfg = yaml.safe_load('\n'.join(out))
    # estimators: add/replace ron
    est = [k for k, v in cfg.items() if isinstance(v, dict) and v.get('class') in ('Lift', 'LiftPlate', 'FpcfEstimator')]
    res, block = [], None
    for ln in out:
        if ln and not ln.startswith(' ') and ln.endswith(':'):
            block = ln[:-1]
            res.append(ln)
            if block in est:
                res.append(f'  ron: {RON}')
            continue
        if block in est and ln.strip().startswith('ron:'):
            continue
        res.append(ln)
    txt = '\n'.join(res)
    cfg = yaml.safe_load(txt)
    for d in SEEDS:
        c = cfg[d]
        assert c['readout_noise'] is True and c['readout_level'] == RON and c['photon_noise'] is True, (path, d)
        assert c['photon_seed'] == SEEDS[d]['photon_seed'] and c['readout_seed'] == SEEDS[d]['readout_seed'], (path, d)
    for k in est:
        assert cfg[k]['ron'] == RON, (path, k)
    open(path, 'w').write(txt)
    return est


for n in sys.argv[1:]:
    e = patch(f'fpcf/{n}.yml')
    print(n, 'estimators:', ','.join(e) or 'none')
