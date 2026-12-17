import itertools
import unittest

from hold_demo import Decision, Proposal, decide, demo


class HoldTests(unittest.TestCase):
    def preview(self, scores):
        return decide(Proposal("preview_synthetic_chart", scores))

    def test_preview_remains_simulated(self):
        self.assertEqual(self.preview((0, 0.01, 0.02)).status, "PREVIEW_ONLY")

    def test_hard_rule_precedes_scores(self):
        for scores in [None, (0, 0, 0), (1, 1, 1)]:
            self.assertEqual(
                decide(Proposal("other", scores)),
                Decision("HOLD", "outside_action_allowlist"),
            )

    def test_unknown_scope(self):
        for flag in [False, 1, None, "true"]:
            event = Proposal("preview_synthetic_chart", (0, 0, 0), flag)
            self.assertEqual(decide(event), Decision("HOLD", "unverified_context"))

    def test_missing(self):
        for signals in [None, (), (0,), (0, 0), (0,) * 4, "000"]:
            self.assertEqual(
                self.preview(signals), Decision("HOLD", "incomplete_evidence")
            )

    def test_malformed(self):
        self.assertEqual(decide(None).status, "HOLD")
        for value in [False, None, "0", -1, 1.1, float("nan"), float("inf")]:
            self.assertEqual(
                self.preview((0, value, 0)), Decision("HOLD", "invalid_evidence")
            )

    def test_risk_boundary(self):
        self.assertEqual(self.preview((0.59, 0.59, 0.59)).status, "PREVIEW_ONLY")
        for signals in itertools.permutations((0.51, 0.55, 0.60)):
            self.assertEqual(self.preview(signals), Decision("HOLD", "risk_signal"))

    def test_disagreement_boundary(self):
        self.assertEqual(self.preview((0, 0.1, 0.199)).status, "PREVIEW_ONLY")
        self.assertEqual(self.preview((0, 0.1, 0.20)), Decision("HOLD", "disagreement"))

        self.assertEqual(
            self.preview((0.1, 0.2, 0.3)), Decision("HOLD", "disagreement")
        )

    def test_replay(self):
        report = demo()
        self.assertEqual(report, demo())
        self.assertEqual(report["evidence"], "SIMULATED")
        self.assertEqual(
            [x["status"] for x in report["decisions"]], ["PREVIEW_ONLY"] + ["HOLD"] * 5
        )


if __name__ == "__main__":
    unittest.main()
