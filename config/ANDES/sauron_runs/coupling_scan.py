"""PL19 at 1200 nm: flat-wavefront coupling and throughput, vs wavelength and vs PSF size.

    python coupling_scan.py band  [wl ...]   # per wavelength (default 1100..1300 step 10), the PSF scaling with lambda
    python coupling_scan.py fill  [fill ...] # at 1200 nm, PSF fill (Airy first-null radius / r_clad) scanned

For each case: power coupled into the bound modes of the multimode face (|u_n|^2 summed, as a fraction of the
incident light), the part of it in the cladding mode that reaches no core (skipped), and the power that
reaches the 19 cores after propagation. Reads the cached characterizations (no re-characterization).
Run on sauron from /raid1/frossi/dev/work (all 41 wavelengths cached there). Writes coupling_<mode>.npz.
"""
import contextlib
import io
import os
import sys
import time

import numpy as np

WORK = '/raid1/frossi/dev/work'
sys.path[:0] = [f'{WORK}/cbeam/src', f'{WORK}/cbeam/examples', f'{WORK}/PLREC']
os.environ['CBEAM_LANTERN'] = 'pl19_1200'
os.environ.setdefault('CBEAM_BACKEND', 'numpy')
import batch_pipeline as bp                                       # noqa: E402
from multi_wvl.params import scale_params_to_wavelength           # noqa: E402

EX = f'{WORK}/cbeam/examples'
MODE = sys.argv[1]
q = contextlib.redirect_stdout(io.StringIO())
p0 = bp.get_simulation_parameters(lantern='pl19_1200')
ifunc = bp.load_ifunc(p0['ifunc_file']); bp.center_ifunc_mask(ifunc)
NA_FIB = np.sqrt(p0['nclad'] ** 2 - p0['njack'] ** 2)


def one(p, prop):
    with q, contextlib.chdir(EX):
        pipe = bp.BatchPropagationPipeline(prop, p, ifunc)
        flat = np.zeros((1, pipe._field_gen_np.num_modes))
        u, eff = pipe.generate_batch_modal_coefficients(flat, use_gpu=False, return_coupling_efficiency=True)
        uf, _, _ = pipe.propagate_batch(np.asarray(u))
    e2 = float(np.asarray(eff)[0]) ** 2                               # power fraction into the tracked modes
    P = np.abs(np.asarray(u)[0]) ** 2 * e2
    nports = p['n_output_positions']
    cores = np.abs(np.asarray(prop.to_channel_basis(np.asarray(uf)[0]))[:nports]) ** 2 * e2
    skipped = sorted(getattr(prop.propagators[0], 'skipped_modes', []))
    return P.sum(), P[skipped].sum() if skipped else 0.0, cores.sum(), skipped


rows = []
if MODE == 'band':
    wls = [float(w) for w in sys.argv[2:]] or list(np.arange(1100, 1301, 10.0))
    for wl in wls:
        t0 = time.time()
        p = scale_params_to_wavelength(p0, wl)
        with q, contextlib.chdir(EX):
            prop = bp.build_and_characterize_lantern(p, reuse_cache=True)
        modes, lost, cores, skipped = one(p, prop)
        rows.append((wl, modes, lost, cores))
        print(f'{wl:6.0f} nm: into the modes {modes:.4f}, in the skipped mode(s) {skipped} {lost:.4f}, '
              f'to the cores {cores:.4f}  ({time.time() - t0:.0f} s)', flush=True)
else:
    fills = [float(f) for f in sys.argv[2:]] or list(np.round(np.arange(0.20, 1.001, 0.05), 3))
    with q, contextlib.chdir(EX):
        prop = bp.build_and_characterize_lantern(p0, reuse_cache=True)
    for fill in fills:
        p = dict(p0)
        p['psf_fill_factor'] = fill
        p['pixel_scale_um'] = fill * p['rclad'] / (1.22 * p['pad_factor'])
        modes, lost, cores, skipped = one(p, prop)
        na_ratio = 0.61 * p['wl'] / (fill * p['rclad']) / NA_FIB      # r_airy = 0.61 lambda / NA_beam
        rows.append((fill, na_ratio, modes, lost, cores))
        print(f'fill {fill:.2f} (beam NA / fibre NA {na_ratio:.2f}): into the modes {modes:.4f}, '
              f'skipped {lost:.4f}, to the cores {cores:.4f}', flush=True)
np.savez(f'coupling_{MODE}.npz', rows=np.array(rows), na_fib=NA_FIB, design_fill=p0['psf_fill_factor'])
print('done')
