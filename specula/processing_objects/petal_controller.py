from specula.base_processing_obj import BaseProcessingObj, InputDesc, OutputDesc
from specula.connections import InputValue
from specula.base_value import BaseValue
from specula import cpuArray, np


class PetalController(BaseProcessingObj):
    """Two-wavelength petal controller with fringe protection (estimator-agnostic: LIFT or FPCF outputs).

    Once per exposure, per petal j, from the wrapped estimates g1, g2 (nm, the estimators' sign convention):
      1. single-shot unwrap over +-max_capture: the integers k1, k2 minimising |p1 - p2|, p_i = g_i + k_i lambda_i;
         residual estimate p = inverse-variance mean of p1, p2; agreement a = |p1 - p2|.
      2. a < agree_tol (the channels agree on one fringe):
           |p| <  big  -> c += gain_small * p                         (tracking, noise averaging)
           |p| >= big  -> if a < strong_tol (strong agreement): applied at once with gain_big;
                          otherwise (marginal agreement) only if the absolute petal position p + c agrees within
                          confirm_tol with the previous exposure's (two consistent exposures); else held
      3. a >= agree_tol: if both |g1| and |g2| < small_zone, c += gain_small * mean(g1, g2); otherwise held.
    A single wrong fringe therefore never moves the mirror. No update before start_time.
    Output out_comm: the petal DM command (nm), same convention as the ANDES integrators it replaces.
    out_flag per petal: 0 held, 1 small, 2 big (confirmed), 3 big pending, 4 disagreement but near zero,
    5 big applied at once (strong agreement). strong_tol=None: every big jump needs confirmation.
    """

    def __init__(self,
                 lambda_1: float,
                 lambda_2: float,
                 n_petals: int = 5,
                 max_capture: float = None,
                 agree_tol: float = 40.0,
                 big: float = 400.0,
                 confirm_tol: float = 300.0,
                 gain_small: float = 0.5,
                 gain_big: float = 1.0,
                 small_zone: float = 250.0,
                 start_time: float = 0.2,
                 strong_tol: float = None,
                 target_device_idx: int = None,
                 precision: int = None):
        super().__init__(target_device_idx=target_device_idx, precision=precision)
        self.l1, self.l2 = float(lambda_1), float(lambda_2)
        lam_s = self.l1 * self.l2 / abs(self.l2 - self.l1)
        self.span = float(max_capture) if max_capture is not None else lam_s / 2
        self.n = int(n_petals)
        self.agree_tol, self.big, self.confirm_tol = float(agree_tol), float(big), float(confirm_tol)
        self.gs, self.gb, self.small_zone = float(gain_small), float(gain_big), float(small_zone)
        self.start_time = float(start_time)
        self.strong_tol = float(strong_tol) if strong_tol is not None else -1.0
        self.c = np.zeros(self.n)
        self.d_prev = np.full(self.n, np.nan)
        self.inputs['in_pistons_1'] = InputValue(type=BaseValue)
        self.inputs['in_pistons_2'] = InputValue(type=BaseValue)
        self.out_comm = BaseValue(value=self.xp.zeros(self.n, dtype=self.dtype),
                                  target_device_idx=target_device_idx, precision=precision)
        self.out_flag = BaseValue(value=self.xp.zeros(self.n, dtype=self.dtype),
                                  target_device_idx=target_device_idx, precision=precision)
        self.outputs['out_comm'] = self.out_comm
        self.outputs['out_flag'] = self.out_flag

    @classmethod
    def input_names(cls):
        return {'in_pistons_1': InputDesc(BaseValue, 'Wrapped pistons at lambda_1 (nm)'),
                'in_pistons_2': InputDesc(BaseValue, 'Wrapped pistons at lambda_2 (nm)')}

    @classmethod
    def output_names(cls):
        return {'out_comm': OutputDesc(BaseValue, 'Petal DM command (nm)'),
                'out_flag': OutputDesc(BaseValue, 'Per-petal action flag')}

    def _unwrap(self, g1, g2):
        best = None
        for k1 in range(-int(self.span / self.l1) - 1, int(self.span / self.l1) + 2):
            p1 = g1 + k1 * self.l1
            p2 = g2 + np.round((p1 - g2) / self.l2) * self.l2
            if abs(p1) <= self.span and (best is None or abs(p1 - p2) < best[0]):
                best = (abs(p1 - p2), (p1 / self.l1 ** 2 + p2 / self.l2 ** 2) / (1 / self.l1 ** 2 + 1 / self.l2 ** 2))
        return best[1], best[0]

    def trigger(self):
        g1 = np.asarray(cpuArray(self.local_inputs['in_pistons_1'].get_value()), dtype=float)
        g2 = np.asarray(cpuArray(self.local_inputs['in_pistons_2'].get_value()), dtype=float)
        flag = np.zeros(self.n)
        if self.t_to_seconds(self.current_time) >= self.start_time:
            for j in range(self.n):
                p, a = self._unwrap(g1[j], g2[j])
                if a < self.agree_tol:
                    d = p + self.c[j]                      # absolute petal position, estimator units
                    if abs(p) < self.big:
                        self.c[j] += self.gs * p; flag[j] = 1
                    elif a < self.strong_tol:
                        self.c[j] += self.gb * p; flag[j] = 5
                    elif np.isfinite(self.d_prev[j]) and abs(d - self.d_prev[j]) < self.confirm_tol:
                        self.c[j] += self.gb * p; flag[j] = 2
                    else:
                        flag[j] = 3
                    self.d_prev[j] = d
                else:
                    self.d_prev[j] = np.nan
                    if abs(g1[j]) < self.small_zone and abs(g2[j]) < self.small_zone:
                        self.c[j] += self.gs * 0.5 * (g1[j] + g2[j]); flag[j] = 4
        self.out_comm.value[:] = self.to_xp(self.c, dtype=self.dtype)
        self.out_comm.generation_time = self.current_time
        self.out_flag.value[:] = self.to_xp(flag, dtype=self.dtype)
        self.out_flag.generation_time = self.current_time
