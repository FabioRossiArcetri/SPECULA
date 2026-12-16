"""SPECULA Lift (defocus) and LiftPlate (plate) on the same noise-free calibration frames (run from ~/andes_run):
    python fpcf/lift_check_plate.py [nframes] [gpu]
Frames: the flat one and the first `nframes` 'base' frames (pistons U(+-1300 nm), no nuisance modes). The images
are diffraction limited, like LIFT's internal model, so LIFT is exact where it converges; the check tells whether
LiftPlate is wired correctly (the flat frame and the converged frames must give ~0 error) and compares capture.
Sign: LIFT's pistons are minus the commanded ones (checked on the defocus run)."""
import glob, sys, time
import numpy as np
import yaml
from astropy.io import fits
import specula
nfr = int(sys.argv[1]) if len(sys.argv) > 1 else 60
gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 0
specula.init(gpu, precision=1)
from specula.data_objects.simul_params import SimulParams     # noqa: E402
from specula.data_objects.ifunc import IFunc                  # noqa: E402
from specula.processing_objects.lift import Lift              # noqa: E402
from iteras.calib_manager import CalibManager                 # noqa: E402
sys.path.insert(0, '.')
from fpcf_e2e.lift_plate import LiftPlate                     # noqa: E402

meta = np.load('fpcf/fpcf_calib_meta.npy', allow_pickle=True)
kind = np.array([m[0] for m in meta])
sel = np.r_[np.where(kind == 'flat')[0], np.where(kind == 'base')[0][:nfr]]
LAMS = {1: 1150.0, 2: 1255.0}
res = {}
for div, run, cfgf in (('defocus', 'fpcf_calib', 'fpcf/fpcf_open_m8.yml'),
                       ('plate', 'fpcf_calib_plate', 'fpcf/fpcf_open_m8_plate.yml')):
    d = sorted(glob.glob(f'output/{run}/*/'))[-1]
    cmd = fits.getdata(d + 'cmd.fits').astype(float)[sel, :5]
    cfg = yaml.safe_load(open(cfgf))
    root = cfg['main']['root_dir']
    sp = SimulParams(pixel_pupil=400, pixel_pitch=0.0975, root_dir=root, time_step=0.002, total_time=1.0)
    ifunc = IFunc.restore(CalibManager(root).filename('ifunc', 'ANDES_400pix_all_modes'), target_device_idx=gpu)
    for ch in (1, 2):
        c = cfg[f'liftestimator{ch}']
        pars = {k: v for k, v in c.items() if k not in ('class', 'inputs', 'outputs', 'simul_params_ref',
                                                        'ifunc_object', 'gui_pos')}
        K = LiftPlate if c['class'] == 'LiftPlate' else Lift
        L = K(simul_params=sp, ifunc=ifunc, target_device_idx=gpu, precision=1, **pars)
        cube = fits.getdata(d + f'det{ch}.fits')
        est = np.zeros((len(sel), 5))
        t0 = time.time()
        for i, k in enumerate(sel):
            _, coeffs, it = L.phaseEstimation(L.to_xp(np.asarray(cube[k], np.float32)))
            est[i] = -np.asarray(specula.cpuArray(coeffs[:5]), float)
        lam = LAMS[ch]
        e = (est - cmd + lam / 2) % lam - lam / 2                       # wrapped error, nm
        r = np.sqrt((e ** 2).mean(1))
        res[(div, ch)] = (est, cmd, e)
        print(f'{div:8s} ch{ch} ({c["class"]}): flat-frame error {r[0]:.2f} nm; {len(sel)-1} frames: median rms '
              f'{np.median(r[1:]):.2f} nm, converged (<10 nm) {np.mean(r[1:] < 10)*100:.0f}%, '
              f'failed (>lam/20) {np.mean(r[1:] > lam/20)*100:.0f}%  [{(time.time()-t0)/len(sel)*1e3:.0f} ms/frame]',
              flush=True)
np.save('fpcf/lift_check_plate.npy', res, allow_pickle=True)
