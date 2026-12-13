import sys
import unittest
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "tess-tno2-sector19"
sys.path.insert(0, str(EXPERIMENT))

try:
    import numpy as np

    from link_epochs import fit_chain, forward_candidate_rows, moving_followup_candidate_rows
except ImportError as exc:  # experiment dependencies are optional for the stdlib framework tests
    np = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(np is None, f"experiment dependencies unavailable: {IMPORT_ERROR}")
class LinkEpochs(unittest.TestCase):
    def test_fit_chain_recovers_linear_motion_and_parallax(self):
        refs = [0.0, 1096.0, 1469.0]
        earth = [
            np.array([-0.07, -0.27]),
            np.array([-0.06, -0.27]),
            np.array([0.07, -0.26]),
        ]
        derivatives = [
            np.array([0.01739, 0.00074]),
            np.array([0.01740, 0.00079]),
            np.array([0.01740, 0.00139]),
        ]
        epochs = [
            {
                "reference_epoch_btjd": ref,
                "earth_projection_au": ep,
                "earth_derivative_au_day": edot,
            }
            for ref, ep, edot in zip(refs, earth, derivatives)
        ]
        expected = np.array([0.1, -0.2, 0.002, -0.0001, 0.8])
        chain = []
        for epoch in epochs:
            dt = epoch["reference_epoch_btjd"] - refs[0]
            xi = expected[0] + expected[2] * dt - expected[4] * epoch["earth_projection_au"][0]
            eta = expected[1] + expected[3] * dt - expected[4] * epoch["earth_projection_au"][1]
            vxi = expected[2] - expected[4] * epoch["earth_derivative_au_day"][0]
            veta = expected[3] - expected[4] * epoch["earth_derivative_au_day"][1]
            chain.append({
                "xi_deg": xi,
                "eta_deg": eta,
                "vxi_deg_day": vxi,
                "veta_deg_day": veta,
            })
        fit = fit_chain(chain, epochs)
        self.assertLess(fit["chi2"], 1e-15)
        self.assertAlmostEqual(fit["heliocentric_rate_xi_deg_day"], expected[2], places=10)
        self.assertAlmostEqual(fit["heliocentric_rate_eta_deg_day"], expected[3], places=10)
        self.assertAlmostEqual(fit["parallax_deg"], expected[4], places=10)
        self.assertAlmostEqual(fit["distance_au"], 57.29577951308232 / expected[4], places=7)

    def test_forward_candidates_prefer_current_consistency_filtered_rows(self):
        rows, source = forward_candidate_rows({
            "post_selection_consistency_filtered_candidates": [{"rank": 3, "calibrated_matched_filter_snr": 7.2}],
            "consistent_candidates": [{"rank": 2}],
            "forward_time": {"clustered_candidates": [{"rank": 1}]},
        })
        self.assertEqual(rows, [{"rank": 3, "calibrated_matched_filter_snr": 7.2, "z": 7.2}])
        self.assertEqual(source, "consistency-filtered")

    def test_forward_candidates_accept_legacy_consistency_rows_before_raw_clusters(self):
        rows, source = forward_candidate_rows({
            "consistent_candidates": [{"rank": 2}],
            "forward_time": {"clustered_candidates": [{"rank": 1}]},
        })
        self.assertEqual(rows, [{"rank": 2}])
        self.assertEqual(source, "consistency-filtered")

        rows, source = forward_candidate_rows({
            "forward_time": {"clustered_candidates": [{"rank": 1}]},
        })
        self.assertEqual(rows, [{"rank": 1}])
        self.assertEqual(source, "raw-forward-clusters")

    def test_empty_consistency_rows_do_not_fall_back_to_raw_clusters(self):
        rows, source = forward_candidate_rows({
            "post_selection_consistency_filtered_candidates": [],
            "forward_time": {"clustered_candidates": [{"rank": 1}]},
        })
        self.assertEqual(rows, [])
        self.assertEqual(source, "consistency-filtered")

    def test_moving_followup_candidates_keep_consistency_failed_ranks(self):
        rows, source = moving_followup_candidate_rows({
            "post_selection_candidate_matched_calibrations": [
                {"rank": 1, "paper_consistency": {"passed": False}},
                {"rank": 2, "paper_consistency": {"passed": True}},
            ],
            "post_selection_consistency_filtered_candidates": [{"rank": 2}],
        })
        self.assertEqual([row["rank"] for row in rows], [1, 2])
        self.assertEqual(source, "moving-followup-production-candidates")



if __name__ == "__main__":
    unittest.main()
