"""SPECULA processing objects for the e2e runs (loaded through main.add_modules: ['fpcf_e2e']).

LiftPlate: SPECULA's Lift (specula/processing_objects/lift.py) with an arbitrary phase plate as its reference
diversity instead of Zernike amplitudes. The plate (OPD in nm on the 400-px pupil, .npy) is resampled to LIFT's
pupil grid with the interpolator LIFT uses for its modes (normalised convolution: divided by the resampled pupil
indicator, as LIFT does for its modes), converted to radians at LIFT's wavelength, and added to LIFT's phase_ref.
Everything else is LIFT unchanged.

The signature repeats Lift's explicitly: the SPECULA/iteras builder reads the __init__ argument names and type
hints (e.g. ifunc_object -> ifunc: IFunc), so *args/**kwargs would hide them.
"""
import numpy as np
from specula import cpuArray
from specula.data_objects.simul_params import SimulParams
from specula.data_objects.ifunc import IFunc
from specula.lib.interp2d import Interp2D
from specula.processing_objects.lift import Lift


class LiftPlate(Lift):
    def __init__(self,
                 simul_params: SimulParams,
                 nPistons: int,
                 nZern: int,
                 wavelengthInNm: float,
                 pix_scale: float,
                 cropped_size: int,
                 ifunc: IFunc,
                 plate_file: str,
                 ref_zern_amp=None,
                 plate_sign: float = 1.0,
                 npix_side: int = None,
                 ron: float = 0.0,
                 n_iter: int = 20,
                 fft_res: int = 2,
                 fix: bool = False,
                 target_device_idx: int = None,
                 precision: int = None):
        if ref_zern_amp is None:
            ref_zern_amp = [0.0, 0.0, 0.0]
        super().__init__(simul_params, nPistons, nZern, wavelengthInNm, pix_scale, cropped_size, ifunc,
                         ref_zern_amp, npix_side=npix_side, ron=ron, n_iter=n_iter, fft_res=fft_res, fix=fix,
                         target_device_idx=target_device_idx, precision=precision)
        plate = np.load(plate_file).astype(np.float64)                     # nm, on the 400-px pupil
        mask2d = cpuArray(ifunc.mask_inf_func)
        if plate.shape != mask2d.shape:
            raise ValueError(f'plate shape {plate.shape} differs from the ifunc mask shape {mask2d.shape}')
        cpu_dtype = np.float32 if self.precision == 1 else np.float64
        interp = Interp2D(plate.shape, (self.gridSize, self.gridSize), dtype=cpu_dtype, xp=np)
        valid = (mask2d != 0)
        weight = interp.interpolate(valid.astype(cpu_dtype))
        ok = weight > 0
        p = interp.interpolate(np.where(valid, plate, 0).astype(cpu_dtype, copy=False))
        p = np.where(ok, p / np.where(ok, weight, 1), 0)
        rad = plate_sign * 2 * np.pi * p / self.wavelengthInNm
        self.phase_ref = self.xp.array(rad, dtype=self.dtype) * self.mask + self.phaseFromCoeffs(self.airef)
        m = cpuArray(self.mask) > 0.5
        self.logger.info(f'LiftPlate: plate {plate_file}, {float(np.sqrt((p[m] ** 2).mean())):.0f} nm rms '
                         f'on LIFT grid {self.gridSize}')
