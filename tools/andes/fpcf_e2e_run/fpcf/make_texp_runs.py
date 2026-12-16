"""Closed-loop ejection runs at a given NGS magnitude and LIFT exposure time (run from ~/andes_run):
    python fpcf/make_texp_runs.py [pl=_smooth,_plate,] <mag> <T_ms> [<mag> <T_ms> ...]
pl: comma-separated plate suffixes ('' = defocus, _plate = even Zernike plate, _smooth = smooth free-form plate);
default '' and _plate.
From the ejection configs (cl_{lift,fpcf}_ej{1,2,5}<pl>.yml: magnitude 8, 100 ms), change
only the NGS magnitude (it drives the pyramid loop too) and the exposure time of the two LIFT detectors (dt).
Estimators, controllers (ANDES PhaseUnwrapper + integrators, per exposure), disturbance histories, seeds unchanged.
Writes fpcf/cl_<est>_ej<n>_m<mag>_t<T><pl>.yml and prints the list of run names.
"""
import sys
import yaml

args = sys.argv[1:]
PLS = ('', '_plate')
if args and args[0].startswith('pl='):
    PLS = tuple(args.pop(0)[3:].split(','))
names = []
for mag, tms in zip(args[0::2], args[1::2]):
    mag, tms = float(mag), int(tms)
    assert tms % 2 == 0, 'the exposure must be a multiple of the 2 ms step'
    for n in (1, 2, 5):
        for est in ('lift', 'fpcf'):
            for pl in PLS:
                src = f'fpcf/cl_{est}_ej{n}{pl}.yml'
                cfg = yaml.safe_load(open(src))
                cfg['wfs_source']['magnitude'] = mag
                for k in ('detector1', 'detector2'):
                    assert abs(cfg[k]['dt'] - 0.1) < 1e-9, (src, k, cfg[k]['dt'])
                    cfg[k]['dt'] = tms / 1000.0
                name = f'cl_{est}_ej{n}_m{mag:g}_t{tms}{pl}'
                cfg['data_store']['store_dir'] = f'./output/{name}/'
                yaml.safe_dump(cfg, open(f'fpcf/{name}.yml', 'w'), sort_keys=False)
                names.append(name)
print(' '.join(names))
