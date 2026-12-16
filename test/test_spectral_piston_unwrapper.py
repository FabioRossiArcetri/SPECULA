import unittest

import numpy as np

import specula
specula.init(0)  # Default target device

from specula import cpuArray
from specula.base_value import BaseValue
from specula.data_objects.lantern_cubic_model import LanternCubicModel
from specula.processing_objects.spectral_piston_unwrapper import SpectralPistonUnwrapper

from test.specula_testlib import cpu_and_gpu


WL = np.arange(1150.0, 1251.0, 10.0)      # 11 wavelengths, as in the reference fits
N_OUT = 3
SPAN = 2000.0


def make_model(target_device_idx=None, sigma=0.001, span=SPAN, conf_min=0.15):
    n_wl = len(WL)
    return LanternCubicModel(
        wavelengths_nm=WL,
        periods_nm=WL.copy(),
        n_terms=np.ones(n_wl, int),
        powers=np.zeros((n_wl, 19), dtype=np.int8),
        weights=np.zeros((n_wl, 2 * N_OUT)),
        offsets=np.zeros((n_wl, 2 * N_OUT)),
        input_mean=np.zeros((n_wl, 19)),
        input_std=np.ones((n_wl, 19)),
        sigma_nm=np.full((n_wl, N_OUT), sigma),
        span_nm=span,
        conf_min=conf_min,
        target_device_idx=target_device_idx)


def wrap(x, period):
    return x - period * np.round(x / period)


def make_inputs(xp, pistons, conf=None, extra_shift=None):
    '''Exact wrapped estimates of *pistons* (n_out,) at every wavelength'''
    pistons = np.asarray(pistons, float)
    ghat = wrap(pistons[:, None], WL[None, :])
    if extra_shift is not None:
        ghat = ghat + extra_shift
    if conf is None:
        conf = np.ones((len(pistons), len(WL)))
    wrapped = BaseValue(target_device_idx=-1 if xp is np else 0)
    wrapped.value = xp.asarray(ghat)
    wrapped.generation_time = 1
    confidence = BaseValue(target_device_idx=-1 if xp is np else 0)
    confidence.value = xp.asarray(np.asarray(conf, float))
    confidence.generation_time = 1
    return {'in_pistons_wrapped': wrapped, 'in_confidence': confidence}


def run(obj, inputs, t=1):
    for name, value in inputs.items():
        value.generation_time = t
        obj.inputs[name].set(value)
    obj.setup()
    obj.check_ready(t)
    obj.trigger()
    obj.post_trigger()


class TestSpectralPistonUnwrapper(unittest.TestCase):

    @cpu_and_gpu
    def test_exact_estimates_are_unwrapped(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx)
        obj = SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        pistons = [0.0, 350.0, -1200.0]
        run(obj, make_inputs(xp, pistons))
        out = cpuArray(obj.outputs['out_pistons'].value)
        agreement = cpuArray(obj.outputs['out_agreement'].value)
        np.testing.assert_allclose(out, pistons, atol=1.0)
        np.testing.assert_allclose(agreement, 1.0, rtol=1e-6)

    @cpu_and_gpu
    def test_pistons_much_larger_than_a_wavelength(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx)
        obj = SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        pistons = [1600.0, -1600.0, 900.0]
        run(obj, make_inputs(xp, pistons))
        np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons'].value), pistons, atol=1.0)

    @cpu_and_gpu
    def test_one_bad_wavelength_is_rejected(self, target_device_idx, xp):
        # one wavelength carries a non-integer error (a wrong estimate, not a
        # wrong fringe): the robust refinement must not be dragged away
        model = make_model(target_device_idx=target_device_idx)
        obj = SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        pistons = [500.0, -800.0, 0.0]
        shift = np.zeros((N_OUT, len(WL)))
        shift[:, 3] = 400.0
        run(obj, make_inputs(xp, pistons, extra_shift=shift))
        out = cpuArray(obj.outputs['out_pistons'].value)
        np.testing.assert_allclose(out, pistons, atol=20.0)
        agreement = cpuArray(obj.outputs['out_agreement'].value)
        self.assertTrue(np.all(agreement < 1.0))

    @cpu_and_gpu
    def test_agreement_gate_holds_inconsistent_estimates(self, target_device_idx, xp):
        # piston 0: one wavelength off (agreement < 1) -> held with the gate; others exact -> kept
        model = make_model(target_device_idx=target_device_idx)
        pistons = [500.0, -800.0, 0.0]
        shift = np.zeros((N_OUT, len(WL)))
        shift[0, 3] = 400.0
        for gate, expect_held in ((None, False), (0.99, True)):
            obj = SpectralPistonUnwrapper(model, min_agreement=gate, target_device_idx=target_device_idx)
            run(obj, make_inputs(xp, pistons, extra_shift=shift))
            out = cpuArray(obj.outputs['out_pistons'].value)
            rejected = cpuArray(obj.outputs['out_rejected'].value)
            raw = cpuArray(obj.outputs['out_pistons_raw'].value)
            np.testing.assert_allclose(raw, pistons, atol=20.0)
            np.testing.assert_allclose(out[1:], pistons[1:], atol=1.0)
            np.testing.assert_allclose(rejected[1:], 0.0)
            if expect_held:
                self.assertEqual(out[0], 0.0)
                self.assertEqual(rejected[0], 1.0)
            else:
                np.testing.assert_allclose(out[0], pistons[0], atol=20.0)
                self.assertEqual(rejected[0], 0.0)

    @cpu_and_gpu
    def test_agreement_gate_validation(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx)
        for bad in (0.0, 1.5, -0.1):
            with self.assertRaises(ValueError):
                SpectralPistonUnwrapper(model, min_agreement=bad, target_device_idx=target_device_idx)

    @cpu_and_gpu
    def test_low_confidence_wavelengths_are_gated(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx)
        obj = SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        pistons = [300.0, -300.0, 0.0]
        conf = np.ones((N_OUT, len(WL)))
        shift = np.zeros((N_OUT, len(WL)))
        # a badly wrong, low-confidence wavelength must not matter at all
        conf[:, 4] = 0.01
        shift[:, 4] = 400.0
        run(obj, make_inputs(xp, pistons, conf=conf, extra_shift=shift))
        np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons'].value), pistons, atol=5.0)

    @cpu_and_gpu
    def test_all_confidence_zero_still_returns_an_estimate(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx)
        obj = SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        pistons = [200.0, 0.0, -200.0]
        conf = np.zeros((N_OUT, len(WL)))
        run(obj, make_inputs(xp, pistons, conf=conf))
        np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons'].value), pistons, atol=1.0)

    @cpu_and_gpu
    def test_capture_range_is_respected(self, target_device_idx, xp):
        # a piston outside the capture range is clipped to 1.5 * pspan
        model = make_model(target_device_idx=target_device_idx, span=200.0)
        obj = SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        pistons = [1500.0, 0.0, 0.0]
        run(obj, make_inputs(xp, pistons))
        out = cpuArray(obj.outputs['out_pistons'].value)
        self.assertLessEqual(abs(out[0]), 1.5 * 200.0 + 1e-3)
        # and the smaller override of the capture range wins
        obj = SpectralPistonUnwrapper(model, pspan=1800.0, target_device_idx=target_device_idx)
        run(obj, make_inputs(xp, pistons))
        np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons'].value), pistons, atol=1.0)

    @cpu_and_gpu
    def test_shape_validation(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx)
        obj = SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        inputs = make_inputs(xp, [0.0, 0.0, 0.0])
        inputs['in_confidence'].value = xp.asarray(np.ones((N_OUT, len(WL) - 1)))
        with self.assertRaises(ValueError):
            run(obj, inputs)

    @cpu_and_gpu
    def test_needs_a_capture_range(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx, span=None)
        with self.assertRaises(ValueError):
            SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        SpectralPistonUnwrapper(model, pspan=1800.0, target_device_idx=target_device_idx)

    @cpu_and_gpu
    def test_wrong_fringe_rejection(self, target_device_idx, xp):
        # a one-step jump of about a wavelength is rejected (output 0, the integrator holds) and
        # the next consistent estimate accepted; a genuine step is rejected once, then confirmed
        model = make_model(target_device_idx=target_device_idx)
        obj = SpectralPistonUnwrapper(model, reject_jump_nm=550.0, target_device_idx=target_device_idx)
        seq = [[100.0, 100.0, 0.0], [100.0, 100.0, 0.0], [1250.0, 100.0, 0.0], [100.0, 1500.0, 0.0],
               [100.0, 1500.0, 0.0]]
        expected_rejected = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]]
        for t, (pistons, rej) in enumerate(zip(seq, expected_rejected), start=1):
            run(obj, make_inputs(xp, pistons), t=t)
            raw = cpuArray(obj.outputs['out_pistons_raw'].value)
            out = cpuArray(obj.outputs['out_pistons'].value)
            np.testing.assert_allclose(raw, pistons, atol=1.0)
            np.testing.assert_array_equal(cpuArray(obj.outputs['out_rejected'].value), rej)
            np.testing.assert_allclose(out, np.where(np.asarray(rej) > 0, 0.0, pistons), atol=1.0)

    @cpu_and_gpu
    def test_no_rejection_by_default(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx)
        obj = SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        for t, pistons in enumerate([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1500.0, 0.0, 0.0]], start=1):
            run(obj, make_inputs(xp, pistons), t=t)
        np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons'].value), [1500.0, 0.0, 0.0], atol=1.0)
        np.testing.assert_array_equal(cpuArray(obj.outputs['out_rejected'].value), 0)

    @cpu_and_gpu
    def test_tracking_keeps_the_fringe(self, target_device_idx, xp):
        # data consistent with the fringe one wavelength away (1300 = 100 + 1200), about as well as with
        # the tracked piston: with tracking the estimate stays on the predicted fringe, without it jumps
        model = make_model(target_device_idx=target_device_idx)
        seq = [[100.0, 100.0, 0.0], [1300.0, 100.0, 0.0]]
        tracked = SpectralPistonUnwrapper(model, track_window_nm=500.0, target_device_idx=target_device_idx)
        plain = SpectralPistonUnwrapper(model, target_device_idx=target_device_idx)
        for t, pistons in enumerate(seq, start=1):
            run(tracked, make_inputs(xp, pistons), t=t)
            run(plain, make_inputs(xp, pistons), t=t)
        raw = cpuArray(tracked.outputs['out_pistons_raw'].value)
        self.assertLess(abs(raw[0] - 100.0), 300.0)
        np.testing.assert_allclose(raw[1:], [100.0, 0.0], atol=1.0)
        np.testing.assert_array_equal(cpuArray(tracked.outputs['out_full_range'].value), 0)
        np.testing.assert_allclose(cpuArray(plain.outputs['out_pistons_raw'].value)[0], 1300.0, atol=1.0)

    @cpu_and_gpu
    def test_tracking_follows_a_genuine_jump(self, target_device_idx, xp):
        # an ejection several microns away: the local solution is poor, the full-range one is taken
        model = make_model(target_device_idx=target_device_idx, span=8000.0)
        obj = SpectralPistonUnwrapper(model, track_window_nm=500.0, target_device_idx=target_device_idx)
        for t, pistons in enumerate([[100.0, 100.0, 0.0], [5100.0, 100.0, -3000.0]], start=1):
            run(obj, make_inputs(xp, pistons), t=t)
        np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons_raw'].value), [5100.0, 100.0, -3000.0], atol=1.0)
        np.testing.assert_array_equal(cpuArray(obj.outputs['out_full_range'].value), [1, 0, 1])

    @cpu_and_gpu
    def test_no_tracking_while_the_residual_is_large(self, target_device_idx, xp):
        # converging from several microns, the piston moves by more than the window per step: the
        # full range is searched (no lock onto a wrong fringe); tracking resumes once the residual is small
        model = make_model(target_device_idx=target_device_idx, span=8000.0)
        obj = SpectralPistonUnwrapper(model, track_window_nm=500.0, target_device_idx=target_device_idx)
        seq = [[5000.0, 0.0, 0.0], [3500.0, 0.0, 0.0], [2450.0, 0.0, 0.0], [300.0, 0.0, 0.0]]
        full_expected = [[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
        for t, (pistons, fl) in enumerate(zip(seq, full_expected), start=1):
            run(obj, make_inputs(xp, pistons), t=t)
            np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons_raw'].value), pistons, atol=1.0)
            np.testing.assert_array_equal(cpuArray(obj.outputs['out_full_range'].value), fl)

    @cpu_and_gpu
    def test_tracking_confirms_a_repeated_step(self, target_device_idx, xp):
        # a genuine 1.33 lambda step (0 -> 1600 nm): the tracked fringe (400 nm) is kept for one step,
        # then the repeated full-range solution is confirmed; a one-step wrong fringe is still ignored
        model = make_model(target_device_idx=target_device_idx, span=8000.0)
        obj = SpectralPistonUnwrapper(model, track_window_nm=500.0, target_device_idx=target_device_idx)
        seq = [[0.0, 100.0, 0.0], [0.0, 100.0, 0.0], [1600.0, 1300.0, 0.0], [1600.0, 100.0, 0.0],
               [1600.0, 100.0, 0.0]]
        expected = [[0.0, 100.0, 0.0], [0.0, 100.0, 0.0], [400.0, 100.0, 0.0], [1600.0, 100.0, 0.0],
                    [1600.0, 100.0, 0.0]]
        for t, (pistons, exp) in enumerate(zip(seq, expected), start=1):
            run(obj, make_inputs(xp, pistons), t=t)
            # the tracked wrong fringe is only approximately 400 nm: the data come from 1600 nm
            np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons_raw'].value), exp, atol=5.0)

    @cpu_and_gpu
    def test_tracking_window_validation(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx)
        obj = SpectralPistonUnwrapper(model, track_window_nm=600.0, target_device_idx=target_device_idx)
        with self.assertRaises(ValueError):
            run(obj, make_inputs(xp, [0.0, 0.0, 0.0]))
        with self.assertRaises(ValueError):
            SpectralPistonUnwrapper(model, track_window_nm=-1.0, target_device_idx=target_device_idx)

    @cpu_and_gpu
    def test_piston_offset(self, target_device_idx, xp):
        model = make_model(target_device_idx=target_device_idx)
        pistons = [500.0, -800.0, 0.0]
        obj = SpectralPistonUnwrapper(model, piston_offset_nm=[10.0, -20.0, 30.0],
                                      target_device_idx=target_device_idx)
        run(obj, make_inputs(xp, pistons))
        np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons'].value), [490.0, -780.0, -30.0], atol=1.0)
        np.testing.assert_allclose(cpuArray(obj.outputs['out_pistons_raw'].value), pistons, atol=1.0)
        one = SpectralPistonUnwrapper(model, piston_offset_nm=25.0, target_device_idx=target_device_idx)
        run(one, make_inputs(xp, pistons))
        np.testing.assert_allclose(cpuArray(one.outputs['out_pistons'].value), np.array(pistons) - 25.0, atol=1.0)
        with self.assertRaises(ValueError):
            SpectralPistonUnwrapper(model, piston_offset_nm=[1.0, 2.0], target_device_idx=target_device_idx)

    def test_names(self):
        for name in ('in_pistons_wrapped', 'in_confidence'):
            self.assertIn(name, SpectralPistonUnwrapper.input_names())
        for name in ('out_pistons', 'out_agreement', 'out_pistons_raw', 'out_rejected', 'out_full_range'):
            self.assertIn(name, SpectralPistonUnwrapper.output_names())


if __name__ == '__main__':
    unittest.main()
