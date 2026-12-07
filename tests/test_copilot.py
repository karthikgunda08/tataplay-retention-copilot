import unittest

from copilot import (
    RetentionBrief,
    _expected_recommended_action,
    _validate_brief,
)


class RetentionBriefValidationTests(unittest.TestCase):
    def test_retention_rules_choose_the_expected_action(self):
        cases = [
            (
                "High",
                24,
                3,
                "Offer an auto-renew setup call and a 7 day grace extension.",
            ),
            (
                "High",
                12,
                2,
                "Offer a loyalty discount of 15 percent on the next three recharges.",
            ),
            (
                "High",
                11,
                0,
                "Offer a free add-on pack for 2 months.",
            ),
            (
                "Medium",
                24,
                3,
                "No retention offer applies; keep monitoring the account.",
            ),
            (
                "Low",
                0,
                0,
                "No retention offer applies; keep monitoring the account.",
            ),
        ]
        for risk_band, tenure, failed, expected in cases:
            with self.subTest(risk_band=risk_band, tenure=tenure, failed=failed):
                self.assertEqual(
                    _expected_recommended_action(risk_band, tenure, failed),
                    expected,
                )

    def test_brief_must_match_action_and_cite_a_retrieved_source(self):
        expected_action = _expected_recommended_action("High", 12, 0)
        brief = RetentionBrief(
            subscriber_id="TP00001",
            risk_band="High",
            recommended_action=expected_action,
            policy_source="retention_offers_policy.txt",
        )

        _validate_brief(
            brief,
            "TP00001",
            "High",
            expected_action,
            {"retention_offers_policy.txt"},
        )

        with self.assertRaisesRegex(ValueError, "recommended_action"):
            _validate_brief(
                brief.model_copy(
                    update={"recommended_action": "Offer a free add-on pack for 2 months."}
                ),
                "TP00001",
                "High",
                expected_action,
                {"retention_offers_policy.txt"},
            )

        with self.assertRaisesRegex(ValueError, "retrieved policy chunks"):
            _validate_brief(
                brief,
                "TP00001",
                "High",
                expected_action,
                {"technical_support_policy.txt"},
            )

        with self.assertRaisesRegex(ValueError, "subscriber_id"):
            _validate_brief(
                brief,
                "TP00002",
                "High",
                expected_action,
                {"retention_offers_policy.txt"},
            )

        with self.assertRaisesRegex(ValueError, "risk_band"):
            _validate_brief(
                brief,
                "TP00001",
                "Medium",
                expected_action,
                {"retention_offers_policy.txt"},
            )


if __name__ == "__main__":
    unittest.main()
