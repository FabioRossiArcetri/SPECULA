from specula.base_processing_obj import BaseProcessingObj, InputDesc, OutputDesc
from specula.base_value import BaseValue
from specula.connections import InputValue
from specula.data_objects.lantern_piston_model import LanternPistonModel


class SpectralPistonUnwrapper(BaseProcessingObj):
    """
    Absolute pistons from per-wavelength wrapped estimates.

    A piston is only observable modulo the wavelength, so a
    :class:`~specula.processing_objects.lantern_cubic_reconstructor.LanternCubicReconstructor`
    returns a wrapped estimate at each wavelength, in ``[-period/2, period/2)``,
    with a confidence. This object fuses them into the absolute piston, the
    multi-wavelength analogue of synthetic-wavelength interferometry.

    The estimate of each piston is the circular maximum-likelihood solution: every
    wavelength votes for the pistons that agree with its wrapped estimate,
    ``J(p) = -sum_w W_w cos(phi_w - 2*pi*p/period_w)``, with the weight
    ``W_w = conf_w * (period_w / (2*pi*sigma_w))**2`` built from the confidence and
    from the per-wavelength error ``sigma_w`` of the model, low-confidence
    wavelengths gated out. The cost is minimised on a coarse grid over the whole
    capture range, then on a fine grid around the coarse minimum, and finally
    polished by iteratively reweighted least squares (Huber) where each wavelength
    may only change the piston by an integer number of its own periods, so a
    single wavelength with the wrong fringe does not bias the result.

    Parameters
    ----------
    piston_model : LanternPistonModel
        The model the wrapped estimates come from: it carries the periods, the
        per-wavelength errors, the capture range and the unwrap settings they were
        fitted for.
    pspan : float [nm], optional
        Capture range: pistons are searched in ``[-pspan, pspan]``. Default is the
        value stored in the model (:attr:`LanternCubicModel.span_nm`), which is the one
        the model was fitted for; override it only for a smaller, better-conditioned
        range.
    conf_min : float [1], optional
        Estimates whose confidence is below this are ignored (default from the model).
    huber_c : float [1], optional
        Huber threshold of the robust refinement, in units of the per-sample
        residual scatter (default from the model).
    n_irls : int [1], optional
        Number of robust refinement iterations (default from the model).
    reject_jump_nm : float [nm], optional
        Wrong-fringe rejection. A wrong fringe is an estimate off by about one
        wavelength for a single step, on which all the wavelengths agree (the
        agreement score does not flag it). With this set, the estimate of a piston is
        rejected -- ``out_pistons`` is 0 for it, so an integrator holds -- when it
        differs from both of the two previous raw estimates by more than
        ``reject_jump_nm + reject_rel * |previous|``. A genuine step is rejected once
        and accepted at the next step, which confirms it. Default None: no rejection.
    reject_rel : float [1], optional
        Relative part of the rejection threshold (default 0.5), so that the
        convergence after a large step is not rejected.
    track_window_nm : float [nm], optional
        Tracking unwrap. In closed loop the piston changes little from one step to the
        next, so the fringe is searched first within ``+-track_window_nm`` of the
        prediction ``(1 - track_gain) * previous raw estimate``. This local solution is
        kept unless its normalised cost (``J / sum of the weights``, in [-1, 1]) is worse
        than the full-range one by more than ``track_tol``: then the full-range solution
        is taken (a genuine jump, an ejection). A wrong fringe is a second minimum of
        about the same depth one wavelength away, so tracking avoids it. Keep the
        window below half the shortest period. Default None: no tracking.
    track_gain : float [1], optional
        Expected fractional correction of the residual per step, for the prediction
        (default 0: the previous estimate).
    track_tol : float [1], optional
        Cost tolerance of the tracking (default 0.15).
    track_confirm : int [1], optional
        Recovery of the tracking (default 2). Where the full-range solution differs from
        the tracked one by more than the window, and has repeated itself (within the
        window) for ``track_confirm`` consecutive steps, it is taken: a genuine step of
        about a wavelength is followed one step late, and a piston that reached a wrong
        fringe (after the convergence or an ejection) is not held there. A single-step
        wrong fringe does not repeat and is ignored.
    track_max_nm : float [nm], optional
        Tracking only where the previous estimate is within ``+-track_max_nm`` (default:
        the window): in the converged loop the residual piston is small and moves little
        per step. A larger residual -- the convergence, an ejection -- moves by more than
        the window in one step, so it is searched over the full range; otherwise the
        tracking could follow a wrong fringe and lock onto it.
    min_agreement : float [1], optional
        Agreement gate: an estimate whose agreement score (see ``out_agreement``) is
        below this is held like a rejected wrong fringe (``out_pistons`` is 0 for it),
        so that a model out of its range does not drive the loop. Default None: no gate.
    piston_offset_nm : list of float [nm], optional
        A fixed offset subtracted from ``out_pistons`` (one value per piston, or one for
        all): the calibration of a static measurement bias. ``out_pistons_raw`` is not
        changed. Default None: no offset.
    target_device_idx : int [1], optional
        Target device for computation (CPU/GPU). Default is None
        (uses global setting).
    precision : int [1], optional
        Precision for computation (0 for double, 1 for single). Default is None
        (uses global setting).

    Outputs
    -------
    out_pistons : BaseValue
        ``(n_outputs,)`` absolute piston estimates [nm].
    out_agreement : BaseValue
        ``(n_outputs,)`` agreement score in [0, 1]: the fraction of the used
        wavelengths consistent with the estimate within a quarter period. Low
        values mean the estimate is ambiguous or the model is out of its range.
    """

    def __init__(self,
                 piston_model: LanternPistonModel,
                 pspan: float = None,
                 conf_min: float = None,
                 huber_c: float = None,
                 n_irls: int = None,
                 sigma_nm: float = None,
                 sigma_floor_nm: float = None,
                 reject_jump_nm: float = None,
                 reject_rel: float = 0.5,
                 track_window_nm: float = None,
                 track_gain: float = 0.0,
                 track_tol: float = 0.15,
                 track_max_nm: float = None,
                 track_confirm: int = 2,
                 min_agreement: float = None,
                 piston_offset_nm=None,
                 target_device_idx: int = None,
                 precision: int = None):

        super().__init__(target_device_idx=target_device_idx, precision=precision)

        if piston_model is None:
            raise ValueError('SpectralPistonUnwrapper needs a piston_model')
        self.model = piston_model
        if piston_offset_nm is None:
            self.piston_offset_nm = None
        else:
            offset = self.xp.asarray(piston_offset_nm, dtype=self.dtype).ravel()
            if offset.size == 1:
                offset = self.xp.full(piston_model.n_outputs, float(offset[0]), dtype=self.dtype)
            if offset.size != piston_model.n_outputs:
                raise ValueError(f'SpectralPistonUnwrapper piston_offset_nm needs 1 or '
                                 f'{piston_model.n_outputs} values, not {offset.size}')
            self.piston_offset_nm = offset

        if pspan is None:
            pspan = piston_model.span_nm
        if pspan is None or pspan <= 0:
            raise ValueError('SpectralPistonUnwrapper needs a positive pspan (the capture range), '
                             'neither given nor stored in the model')
        self.pspan = float(pspan)
        self.conf_min = float(piston_model.conf_min if conf_min is None else conf_min)
        self.huber_c = float(piston_model.huber_c if huber_c is None else huber_c)
        self.n_irls = int(piston_model.n_irls if n_irls is None else n_irls)
        if sigma_nm is not None and sigma_nm <= 0:
            raise ValueError('SpectralPistonUnwrapper sigma_nm must be positive')
        if sigma_floor_nm is not None and sigma_floor_nm < 0:
            raise ValueError('SpectralPistonUnwrapper sigma_floor_nm must be >= 0')
        self.sigma_nm = None if sigma_nm is None else float(sigma_nm)
        self.sigma_floor_nm = 0.0 if sigma_floor_nm is None else float(sigma_floor_nm)
        self._sigma_used = None
        if reject_jump_nm is not None and reject_jump_nm <= 0:
            raise ValueError('SpectralPistonUnwrapper reject_jump_nm must be positive')
        if reject_rel < 0:
            raise ValueError('SpectralPistonUnwrapper reject_rel must be >= 0')
        self.reject_jump_nm = None if reject_jump_nm is None else float(reject_jump_nm)
        self.reject_rel = float(reject_rel)
        if min_agreement is not None and not 0 < min_agreement <= 1:
            raise ValueError('SpectralPistonUnwrapper min_agreement must be in (0, 1]')
        self.min_agreement = None if min_agreement is None else float(min_agreement)
        self._history = []                      # the last two raw estimates
        if track_window_nm is not None and track_window_nm <= 0:
            raise ValueError('SpectralPistonUnwrapper track_window_nm must be positive')
        if not 0 <= track_gain < 1:
            raise ValueError('SpectralPistonUnwrapper track_gain must be in [0, 1)')
        if track_tol < 0:
            raise ValueError('SpectralPistonUnwrapper track_tol must be >= 0')
        self.track_window_nm = None if track_window_nm is None else float(track_window_nm)
        self.track_gain = float(track_gain)
        self.track_tol = float(track_tol)
        if track_max_nm is not None and track_max_nm <= 0:
            raise ValueError('SpectralPistonUnwrapper track_max_nm must be positive')
        self.track_max_nm = self.track_window_nm if track_max_nm is None else float(track_max_nm)
        if int(track_confirm) < 1:
            raise ValueError('SpectralPistonUnwrapper track_confirm must be >= 1')
        self.track_confirm = int(track_confirm)
        self._prev_full = None                  # the previous full-range solution
        self._disagree = None                   # consecutive steps of a repeated, disagreeing full-range solution
        self.full_range = BaseValue('1 where the tracking gave way to the full-range solution',
                                    target_device_idx=target_device_idx, precision=precision)

        self.pistons = BaseValue('absolute piston estimates',
                                 target_device_idx=target_device_idx, precision=precision)
        self.agreement = BaseValue('agreement of the wavelengths with the piston estimate',
                                   target_device_idx=target_device_idx, precision=precision)

        self.pistons_raw = BaseValue('absolute piston estimates before the wrong-fringe rejection',
                                     target_device_idx=target_device_idx, precision=precision)
        self.rejected = BaseValue('1 where the estimate was rejected as a wrong fringe',
                                  target_device_idx=target_device_idx, precision=precision)

        self.inputs['in_pistons_wrapped'] = InputValue(type=BaseValue)
        self.inputs['in_confidence'] = InputValue(type=BaseValue)
        self.outputs['out_pistons'] = self.pistons
        self.outputs['out_agreement'] = self.agreement
        self.outputs['out_pistons_raw'] = self.pistons_raw
        self.outputs['out_rejected'] = self.rejected
        self.outputs['out_full_range'] = self.full_range

    @classmethod
    def input_names(cls):
        return {
            'in_pistons_wrapped': InputDesc(BaseValue,
                                            'Wrapped piston estimates, one column per wavelength'),
            'in_confidence': InputDesc(BaseValue,
                                       'Confidence of each wrapped piston estimate'),
        }

    @classmethod
    def output_names(cls):
        return {
            'out_pistons': OutputDesc(BaseValue, 'Absolute piston estimates'),
            'out_agreement': OutputDesc(BaseValue, 'Agreement score of each piston estimate'),
            'out_pistons_raw': OutputDesc(BaseValue, 'Absolute piston estimates before the rejection'),
            'out_rejected': OutputDesc(BaseValue, '1 where the estimate was rejected as a wrong fringe'),
            'out_full_range': OutputDesc(BaseValue, '1 where the tracking gave way to the full-range solution'),
        }

    def setup(self):
        super().setup()
        wrapped = self.local_inputs['in_pistons_wrapped']
        confidence = self.local_inputs['in_confidence']
        if wrapped is None or confidence is None:
            raise ValueError("both 'in_pistons_wrapped' and 'in_confidence' must be given")
        expected = (self.model.n_outputs, self.model.n_wl)
        for name, value in (('in_pistons_wrapped', wrapped), ('in_confidence', confidence)):
            if value.value is None or tuple(value.value.shape) != expected:
                raise ValueError(f'{name} must have shape {expected}, not '
                                 f'{None if value.value is None else value.value.shape}')
        self.pistons.value = self.xp.zeros(self.model.n_outputs, dtype=self.dtype)
        if self.sigma_nm is not None:
            self._sigma_used = self.xp.full((self.model.n_outputs, self.model.n_wl),
                                            self.sigma_nm, dtype=self.dtype)
        self.agreement.value = self.xp.zeros(self.model.n_outputs, dtype=self.dtype)
        self.pistons_raw.value = self.xp.zeros(self.model.n_outputs, dtype=self.dtype)
        self.rejected.value = self.xp.zeros(self.model.n_outputs, dtype=self.dtype)
        self.full_range.value = self.xp.zeros(self.model.n_outputs, dtype=self.dtype)

        lam = self.model.periods_nm
        if self.track_window_nm is not None and self.track_window_nm >= float(self.xp.min(lam)) / 2:
            raise ValueError(f'SpectralPistonUnwrapper track_window_nm ({self.track_window_nm} nm) must be below half '
                             f'the shortest period ({float(self.xp.min(lam)) / 2} nm)')
        self._lam = lam
        self._wn = 2 * self.xp.pi / lam
        mp = float(self.xp.mean(lam))
        self._mp = mp

        # coarse grid over the whole capture range
        step = max(float(self.xp.min(lam)) / 4, 2 * self.pspan / 6000)
        self._grid = self.xp.arange(-self.pspan, self.pspan + step, step, dtype=self.dtype)
        # fine grid, +-2.5 mean periods around the coarse minimum
        window = 2.5 * mp
        fine_step = max(float(self.xp.min(lam)) / 30, mp / 400)
        self._fine = self.xp.arange(-window, window + fine_step, fine_step, dtype=self.dtype)
        # tracking grid, +-track_window_nm around the prediction, at the fine step
        if self.track_window_nm is not None:
            self._track_grid = self.xp.arange(-self.track_window_nm, self.track_window_nm + fine_step, fine_step,
                                              dtype=self.dtype)

    def _best_of(self, phi, base, candidates):
        '''The candidate (one row per piston) with the lowest circular cost.'''
        xp = self.xp
        cosines = xp.cos(phi[:, :, None] - self._wn[None, :, None] * candidates[:, None, :])
        cost = -xp.sum(base[:, :, None] * cosines, axis=1)
        return candidates[xp.arange(candidates.shape[0]), xp.argmin(cost, axis=1)]

    def _circular_cost_at(self, phi, base, p):
        '''``J = -sum_w base_w cos(phi_w - 2*pi*p/period_w)`` at one piston per output.'''
        return -self.xp.sum(base * self.xp.cos(phi - self._wn[None, :] * p[:, None]), axis=1)

    def _refine(self, ghat, base, p, centre=None):
        '''
        Robust refinement, one integer number of periods per wavelength (Huber IRLS).
        With ``centre``, the result is kept within the tracking window around it.
        '''
        xp = self.xp
        lam = self._lam
        for _ in range(self.n_irls):
            shifted = ghat + xp.round((p[:, None] - ghat) / lam[None, :]) * lam[None, :]
            residual = shifted - p[:, None]
            scatter = 1.4826 * xp.median(xp.abs(residual), axis=1, keepdims=True) + 1e-9
            weight = base * xp.minimum(1.0, self.huber_c * scatter /
                                       xp.maximum(xp.abs(residual), 1e-9))
            denominator = xp.sum(weight, axis=1)
            p = xp.where(denominator > 0,
                         xp.sum(weight * shifted, axis=1) / xp.maximum(denominator, 1e-12), p)
            if centre is not None:
                p = xp.clip(p, centre - self.track_window_nm, centre + self.track_window_nm)
        return p

    def _circular_cost(self, phi, base, candidates):
        '''
        ``J = -sum_w base_w cos(phi_w - 2*pi*candidate/period_w)`` for every piston
        and every candidate: ``(n_outputs, n_candidates)``.
        '''
        cosines = self.xp.cos(phi[:, :, None] - self._wn[None, :, None] * candidates[None, None, :])
        return -self.xp.sum(base[:, :, None] * cosines, axis=1)

    def trigger_code(self):
        xp = self.xp
        ghat = self.local_inputs['in_pistons_wrapped'].value
        conf = self.local_inputs['in_confidence'].value
        lam = self._lam
        model = self.model

        phi = 2 * xp.pi * ghat / lam[None, :]
        # per-wavelength weight: confidence times the inverse variance of the
        # wrapped estimate. The error is the model's fitted one, raised to
        # sigma_floor_nm when the actual wavefront is worse than the one the model
        # was fitted on (the fit residual would otherwise make every wavelength
        # equally, and absurdly, trusted); sigma_nm overrides it entirely.
        if self._sigma_used is None:
            sigma = xp.maximum(model.sigma_nm.T, max(self.sigma_floor_nm, 1e-6))
        else:
            sigma = self._sigma_used
        kappa = (lam[None, :] / (2 * xp.pi * sigma)) ** 2
        # a phasor length above 1 means the model extrapolated, not that it is sure
        weight = xp.minimum(conf, 1.0)
        base = xp.where(conf >= self.conf_min, weight, 0.0) * kappa
        total = xp.sum(base, axis=1, keepdims=True)
        base = xp.where(total > 0, base, kappa)      # all gated out: use all of them

        # coarse grid over the whole capture range
        cost = self._circular_cost(phi, base, self._grid)
        p = self._grid[xp.argmin(cost, axis=1)]

        # fine grid around the coarse minimum
        candidates = xp.clip(p[:, None] + self._fine[None, :], -self.pspan, self.pspan)
        p = self._best_of(phi, base, candidates)
        p = self._refine(ghat, base, p)

        # tracking: the best solution within the window around the prediction, kept
        # unless clearly worse than the full-range one (then: a genuine jump)
        full = xp.zeros(p.shape, dtype=bool)
        if self.track_window_nm is not None and len(self._history) > 0:
            centre = (1.0 - self.track_gain) * self._history[0]
            local = centre[:, None] + self._track_grid[None, :]
            p_loc = self._refine(ghat, base, self._best_of(phi, base, local), centre=centre)
            norm = xp.maximum(xp.sum(base, axis=1), 1e-12)
            j_loc = self._circular_cost_at(phi, base, p_loc) / norm
            j_full = self._circular_cost_at(phi, base, p) / norm
            # no tracking where the residual is large (convergence, ejection): full range there
            full = (j_loc > j_full + self.track_tol) | (xp.abs(self._history[0]) > self.track_max_nm)
            # recovery: a full-range solution that disagrees with the tracked one and repeats is confirmed
            differs = xp.abs(p - p_loc) > self.track_window_nm
            if self._prev_full is None:
                self._disagree = xp.zeros(p.shape, dtype=self.dtype)
                repeats = xp.zeros(p.shape, dtype=bool)
            else:
                repeats = xp.abs(p - self._prev_full) <= self.track_window_nm
            self._disagree = xp.where(differs & repeats, self._disagree + 1,
                                      xp.where(differs, 1.0, 0.0)).astype(self.dtype)
            full = full | (self._disagree >= self.track_confirm)
            self._disagree = xp.where(full, 0.0, self._disagree).astype(self.dtype)
            self._prev_full = p.copy()
            p = xp.where(full, p, p_loc)
        self.full_range.value = full.astype(self.dtype)

        # agreement: fraction of the used wavelengths consistent within a quarter period
        shifted = ghat + xp.round((p[:, None] - ghat) / lam[None, :]) * lam[None, :]
        used = base > 0
        consistent = (xp.abs(shifted - p[:, None]) < lam[None, :] / 4) & used
        self.agreement.value = xp.sum(consistent, axis=1) / xp.maximum(xp.sum(used, axis=1), 1)
        p = xp.clip(p, -1.5 * self.pspan, 1.5 * self.pspan)
        self.pistons_raw.value = p
        reject = xp.zeros(p.shape, dtype=bool)
        if self.reject_jump_nm is not None and len(self._history) == 2:
            consistent = xp.zeros(p.shape, dtype=bool)
            for previous in self._history:
                consistent |= xp.abs(p - previous) <= self.reject_jump_nm + self.reject_rel * xp.abs(previous)
            reject = ~consistent
        if self.min_agreement is not None:
            reject = reject | (self.agreement.value < self.min_agreement)
        self._history = [p.copy()] + self._history[:1]
        self.rejected.value = reject.astype(self.dtype)
        corrected = p if self.piston_offset_nm is None else p - self.piston_offset_nm
        self.pistons.value = xp.where(reject, 0.0, corrected).astype(self.dtype)

    def post_trigger(self):
        super().post_trigger()
        self.pistons.generation_time = self.current_time
        self.agreement.generation_time = self.current_time
        self.pistons_raw.generation_time = self.current_time
        self.rejected.generation_time = self.current_time
        self.full_range.generation_time = self.current_time
