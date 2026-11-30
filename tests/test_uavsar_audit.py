import unittest

import numpy as np

from scripts import run_uavsar_real as real
from src import lbdlpu, mcf


class UavsarAuditTest(unittest.TestCase):
    def test_observed_training_targets_balance_the_noisy_observation(self):
        psi = np.array([[0.0, np.pi/2], [-np.pi/2, np.pi-0.001]])
        truth = np.array([[0.0, 0.2], [-0.2, -0.3]])
        gx, gy = mcf.wrapped_gradients(psi)
        for sign in (-1, 1):
            kx, ky = lbdlpu.observed_ambiguities(sign*psi, sign*truth)
            self.assertTrue(np.any(kx) or np.any(ky))
            lift = mcf.integrate_gradients(sign*gx+mcf.TWO_PI*kx, sign*gy+mcf.TWO_PI*ky, ref=0.0)
            np.testing.assert_allclose(lift, sign*truth+mcf.wrap(sign*(psi-truth)), atol=1e-12)
            np.testing.assert_allclose(mcf.wrap(lift-sign*psi), 0, atol=1e-12)
            self.assertEqual(mcf.residues(sign*psi)[0, 0]+kx[0, 0]+ky[0, 1]-kx[1, 0]-ky[0, 0], 0)

    def test_closure_screen_excludes_the_observed_branch_cut(self):
        curve = np.tile([0.1, np.pi-0.1, np.pi+0.1], (2, 1))
        zero = np.zeros_like(curve)
        phases = np.stack((mcf.wrap(curve), zero, zero))
        scores, _ = real.closure_stats((curve, zero, zero), phases, np.ones_like(curve, dtype=bool))
        self.assertGreater(scores["jump_density"], 0)
        self.assertEqual(scores["low_closure_jump_density"], 0)
        self.assertAlmostEqual(scores["low_closure_edge_fraction"], 1/7)

    def test_injection_reference_stays_on_integer_cycles_when_tied(self):
        signal = np.zeros((2, 2))
        estimate = np.tile([0.0, mcf.TWO_PI], (2, 1))
        valid = np.ones_like(signal, dtype=bool)
        for offset in (0.0, 3*mcf.TWO_PI):
            scores, _ = real.injection_residual(estimate+offset, signal, signal, valid, valid)
            self.assertEqual(scores["slip"], 0.5)
            self.assertEqual(scores["anchor_agreement"], 0.5)
            self.assertEqual(scores["edge_cycle_error_fraction"], 0.5)
            self.assertAlmostEqual(scores["slip_free_rmse"], 0)

    def test_napa_headline_excludes_cross_component_pairs(self):
        rows = [dict(run="baseline", method="snaphu", residual_m=0.02,
                     half_fringe_exceedance=False, same_valid_component=True),
                dict(run="baseline", method="snaphu", residual_m=0.20,
                     half_fringe_exceedance=True, same_valid_component=False)]
        result, = real.napa_pair_summary(rows)
        self.assertEqual(result["n_station_pairs"], 1)
        self.assertEqual(result["rmse_m"], 0.02)
        self.assertEqual(result["cross_component"]["rmse_m"], 0.20)


if __name__ == "__main__":
    unittest.main()
