import pickle
import sys

from specula.base_processing_obj import BaseProcessingObj, InputDesc, OutputDesc
from specula.connections import InputValue
from specula.base_value import BaseValue
from specula import cpuArray, np
from specula.data_objects.pixels import Pixels


class FpcfEstimator(BaseProcessingObj):
    """Focal Plane Closed Form (FPCF) petal-piston estimator for one focal-plane channel.

    One image -> lifted linear solve on the pair features -> leading eigenvector of the 6x6 pair matrix ->
    Levenberg-Marquardt on the exact pair model (optionally with the speckle covariance of the AO residual).
    No temporal information. Output: wrapped pistons (nm) of the 5 ANDES piston modes, with LIFT's sign
    convention (sign=-1 relative to the modal analysis), so it can replace a Lift object.
    The constants come from fpcf/fit_calib.py (clean) or fpcf/fit_rescal.py (residual-averaged).
    """

    def __init__(self,
                 model_file: str,
                 channel: int,
                 variant: str = 'R0',
                 use_cov: bool = True,
                 sign: float = -1.0,
                 ron: float = 0.0,
                 lib_path: str = 'fpcf',
                 target_device_idx: int = None,
                 precision: int = None):
        super().__init__(target_device_idx=target_device_idx, precision=precision)
        if lib_path not in sys.path:
            sys.path.insert(0, lib_path)
        import fpcf_lib
        self.F = fpcf_lib
        models = pickle.load(open(model_file, 'rb'))[int(channel)]
        self.model = models[variant]
        self.cov = models.get(variant + '_cov') if use_cov else None
        self.r0, self.c0 = models['window']
        self.sign = float(sign)
        self.ron2 = float(ron) ** 2
        self.lam = self.model.lam
        self.inputs['in_pixels'] = InputValue(type=Pixels)
        self.out_pistons = BaseValue(value=self.xp.zeros(5, dtype=self.dtype),
                                     target_device_idx=target_device_idx, precision=precision)
        self.out_chi2 = BaseValue(value=self.xp.zeros(1, dtype=self.dtype),
                                  target_device_idx=target_device_idx, precision=precision)
        self.outputs['out_pistons'] = self.out_pistons
        self.outputs['out_chi2'] = self.out_chi2

    @classmethod
    def input_names(cls):
        return {'in_pixels': InputDesc(Pixels, 'Focal-plane image with phase diversity')}

    @classmethod
    def output_names(cls):
        return {'out_pistons': OutputDesc(BaseValue, 'Wrapped petal pistons (nm), LIFT sign convention'),
                'out_chi2': OutputDesc(BaseValue, 'Reduced chi2 of the fit')}

    def trigger(self):
        frame = np.asarray(cpuArray(self.local_inputs['in_pixels'].get_value()), dtype=float)
        s = frame[self.r0:self.r0 + 20, self.c0:self.c0 + 20].ravel()
        th, _, _, chi2 = self.F.fpcf(self.model, s, self.ron2, cov_rel=self.cov)
        p = self.sign * th[:5] * self.lam / (2 * np.pi)
        self.out_pistons.value[:] = self.to_xp(p, dtype=self.dtype)
        self.out_pistons.generation_time = self.current_time
        self.out_chi2.value[:] = chi2
        self.out_chi2.generation_time = self.current_time
