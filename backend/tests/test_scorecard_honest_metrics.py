"""The scorecard's majority-proof metrics, and the report's warning about them."""

import pytest

from scripts import classification_report
from services import motion_classifier, scorecard_card

UNKNOWN = motion_classifier.UNKNOWN


def jet_heavy(predict, alt=None):
    truth = ["jet"] * 88 + ["turboprop"] * 4 + ["piston"] * 4 + ["helicopter"] * 4
    return [(t, predict(t), alt) for t in truth]


class TestHonestMetrics:
    def test_a_jet_only_predictor_is_no_better_than_chance_between_four_classes(self):
        card = scorecard_card.build_card(jet_heavy(lambda t: "jet"))
        assert card["accuracy"] == 0.88
        assert card["balanced_accuracy"] == 0.25
        assert (card["majority_class"], card["majority_accuracy"]) == ("jet", 0.88)

    def test_unknown_counts_as_wrong_not_as_abstaining(self):
        card = scorecard_card.build_card(jet_heavy(lambda t: "jet" if t == "jet" else UNKNOWN))
        assert card["accuracy"] == 1.0
        assert card["balanced_accuracy"] == 0.25

    def test_a_perfect_predictor_scores_one_everywhere(self):
        card = scorecard_card.build_card(jet_heavy(lambda t: t))
        assert (card["balanced_accuracy"], card["macro_f1"]) == (1.0, 1.0)

    def test_macro_f1_of_the_jet_only_predictor(self):
        card = scorecard_card.build_card(jet_heavy(lambda t: "jet"))
        jet_f1 = 2 * 0.88 * 1.0 / (0.88 + 1.0)
        assert card["macro_f1"] == pytest.approx(jet_f1 / 4, abs=1e-3)

    def test_only_classes_with_targets_are_averaged(self):
        card = scorecard_card.build_card([("jet", "jet", None), ("piston", "jet", None)])
        assert card["balanced_accuracy"] == 0.5

    def test_undefined_with_no_targets(self):
        card = scorecard_card.build_card([])
        assert card["balanced_accuracy"] is None and card["macro_f1"] is None
        assert card["majority_class"] is None and card["majority_accuracy"] is None

    def test_each_altitude_band_carries_its_own(self):
        rows = [("jet", "jet", 9_000.0), ("piston", "jet", 9_000.0), ("piston", "piston", 500.0)]
        bands = scorecard_card.build_card(rows)["by_altitude"]
        assert bands[">6km"]["balanced_accuracy"] == 0.5
        assert bands["<1km"]["balanced_accuracy"] == 1.0
        assert bands["1-3km"]["balanced_accuracy"] is None and bands["1-3km"]["macro_f1"] is None

    def test_existing_keys_are_unchanged(self):
        card = scorecard_card.build_card(jet_heavy(lambda t: "jet"))
        assert (card["targets"], card["decided"], card["coverage"]) == (100, 100, 1.0)
        assert card["per_class"]["jet"] == {"targets": 88, "recall": 1.0, "precision": 0.88}


class TestReportWarning:
    def test_warns_when_accuracy_is_within_two_points_of_the_majority(self):
        card = scorecard_card.build_card(jet_heavy(lambda t: "jet"))
        assert "always guessing jet" in classification_report.majority_warning(card)

    def test_silent_when_clearly_better(self):
        card = scorecard_card.build_card(jet_heavy(lambda t: t))
        assert classification_report.majority_warning(card) is None

    def test_silent_for_a_model_that_trades_majority_accuracy_for_the_rare_classes(self):
        # Finds every rare aircraft but calls 6 of the 88 jets turboprop: raw
        # accuracy 0.94 (barely above always-jet's 0.88) yet balanced accuracy
        # ~0.98. That is the trade a class-balanced model makes on purpose.
        truth = ["jet"] * 88 + ["turboprop"] * 4 + ["piston"] * 4 + ["helicopter"] * 4
        pred = ["turboprop"] * 6 + ["jet"] * 82 + truth[88:]
        card = scorecard_card.build_card([(t, p, None) for t, p in zip(truth, pred)])
        assert card["accuracy"] - card["majority_accuracy"] <= 0.07
        assert classification_report.majority_warning(card, margin=0.07) is None

    def test_silent_with_nothing_decided(self):
        assert classification_report.majority_warning(scorecard_card.build_card([])) is None

    def test_the_summary_line_prints_them(self, capsys):
        card = scorecard_card.build_card(jet_heavy(lambda t: "jet"))
        classification_report.print_card("title", card)
        out = capsys.readouterr().out
        assert "balanced_accuracy=0.25" in out and "majority=jet@0.88" in out and "warning:" in out
