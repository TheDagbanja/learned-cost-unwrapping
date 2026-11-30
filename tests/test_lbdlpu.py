import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import lbdlpu, mcf, metrics
from scripts.lbdlpu_experiment import CSV_FIELDS, paired_report, phase_summary, read_reusable_rows


class LBDLPUSignednessTest(unittest.TestCase):
    def test_neutral_control_preserves_magnitude_probabilities(self):
        p = np.array([0.03, 0.15, 0.35, 0.39, 0.08])[None, :, None, None]
        q = lbdlpu.sign_neutral(p)
        np.testing.assert_allclose(q[:, 2], p[:, 2])
        np.testing.assert_allclose(q[:, [0, 1]] + q[:, [4, 3]], p[:, [0, 1]] + p[:, [4, 3]])
        np.testing.assert_allclose(q, q[:, ::-1])

    def test_three_class_cost_matches_original(self):
        logits = np.random.default_rng(1).normal(size=(6, 7, 8))
        first, second = lbdlpu.marginal_costs(mcf._softmax(logits.reshape(2, 3, 7, 8), axis=1))
        self.assertIsNone(second)
        for calculated, expected in zip(first, mcf.edge_costs_from_logits(logits)):
            np.testing.assert_allclose(calculated, expected)

    def test_marginal_costs_charge_second_unit_after_first(self):
        p = np.broadcast_to(np.array([0.01, 0.02, 0.27, 0.69, 0.01])[None, :, None, None],
                            (2, 5, 3, 3))
        first, second = lbdlpu.marginal_costs(p)
        np.testing.assert_allclose(first[0] + second[0], -np.log(0.011))
        for a, b in zip(first, second):
            self.assertTrue(np.all(b >= a))
        # For one unit the capacity-one tier is cheaper. For two units it is
        # exhausted, and reversing the query uses the separate negative costs.
        arcs = [(0, 1, 2, 4, None), (0, 1, 5, 7, None)]
        self.assertEqual(mcf._flows_ortools(2, [1, -1], arcs, 8, [1, 8]), [1, 0])
        self.assertEqual(mcf._flows_ortools(2, [2, -2], arcs, 8, [1, 8]), [1, 1])
        self.assertEqual(mcf._flows_ortools(2, [-2, 2], arcs, 8, [1, 8]), [-1, -1])

    def test_controlled_solutions_balance_residues(self):
        rng = np.random.default_rng(42)
        psi = rng.uniform(-np.pi, np.pi, size=(7, 8))
        prob = mcf._softmax(rng.normal(size=(2, 5, 7, 8)), axis=1)
        self.assertTrue(mcf.residues(psi).any())
        for p in (prob, lbdlpu.sign_neutral(prob)):
            first, second = lbdlpu.marginal_costs(p)
            for tier in (None, second):
                phi = lbdlpu.solve(psi, first, tier)
                self.assertEqual(metrics.residue_balance_violations(phi, psi), 0)
                np.testing.assert_allclose(mcf.wrap(phi - psi), 0, atol=1e-10)

    def test_cost_symmetry_preserves_signed_means_and_tier_order(self):
        rng = np.random.default_rng(15)
        psi = rng.uniform(-np.pi, np.pi, size=(7, 8))
        prob = mcf._softmax(rng.normal(size=(2, 5, 7, 8)), axis=1)
        first, second = lbdlpu.marginal_costs(prob)
        symmetric_first = lbdlpu.average_directional_costs(first)
        symmetric_second = lbdlpu.average_directional_costs(second)
        for source, symmetric in ((first, symmetric_first), (second, symmetric_second)):
            for i in (0, 2):
                np.testing.assert_array_equal(symmetric[i], symmetric[i + 1])
                np.testing.assert_allclose(symmetric[i] + symmetric[i + 1], source[i] + source[i + 1])
        for cheap, expensive in zip(symmetric_first, symmetric_second):
            self.assertTrue(np.all(cheap <= expensive))
        phi = lbdlpu.solve(psi, symmetric_first, symmetric_second)
        self.assertEqual(metrics.residue_balance_violations(phi, psi), 0)
        np.testing.assert_allclose(mcf.wrap(phi - psi), 0, atol=1e-10)

    def test_report_uses_paired_scenes_and_exact_tail_count(self):
        self.assertEqual(phase_summary([1, 1, 1, 7])[3], 7)
        signed = [{"scene": "01", "rmse": 1, "slip": 0}, {"scene": "02", "rmse": 3, "slip": .04}]
        neutral = [{"scene": "02", "rmse": 4, "slip": .05}, {"scene": "01", "rmse": 1, "slip": 0}]
        report = paired_report(signed, neutral, 20, np.random.default_rng(1),
                               {"01": "tile1", "02": "tile2"})
        self.assertEqual(report["reference_minus_candidate"]["cvar95"], 1)
        self.assertEqual(report["reference_minus_candidate"]["cat_slip_005"], 0.5)
        self.assertEqual(report["leave_one_tile_out"]["tile2"]["cvar95"], 0)
        self.assertEqual(report["candidate_win_fraction"], 0.5)

    def test_reuse_validates_protocol_and_complete_scene_pairs(self):
        manifest = {
            "split": "test", "index_sha256": "index", "patches": 1, "limit": 1,
            "snaphu": None, "device": "cpu", "batch_size": 1, "cost_scale": 1000,
            "eps": .001, "clip": 8, "water_policy": "valid-only",
            "checkpoints": {"source3": {"sha256": "checkpoint"}}, "complete": True,
        }
        scene = {"scene": "01", "sensor": "nisar", "difficulty": "dense"}
        row = dict.fromkeys(CSV_FIELDS, 0)
        row.update(scene, run="source3", method="signed", rmse=1.25)
        methods = {"source3": ["signed", "neutral", "neutral_cost"]}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with (directory / "per_scene.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerow(row)
            reused = read_reusable_rows(directory, manifest, {"01": scene}, methods)
            self.assertEqual(reused["source3", "signed"]["01"]["rmse"], 1.25)
            with self.assertRaisesRegex(ValueError, "cost_scale"):
                read_reusable_rows(directory, dict(manifest, cost_scale=8), {"01": scene}, methods)
            with self.assertRaisesRegex(ValueError, "missing scenes"):
                read_reusable_rows(directory, manifest, {"01": scene, "02": scene}, methods)


if __name__ == "__main__":
    unittest.main()
