"""The scorecard's arithmetic, with no server state.

Split out of services.target_classification so the offline tools
(scripts/classification_report.py, run on a laptop against the detection
export) score with exactly the arithmetic the live card uses, without
importing the server's stack. target_classification re-exports what it used
to define here.
"""

import math

from services import motion_classifier
from services.target_identity import TARGET_CLASSES

# Altitude bands for the scorecard, upper bound exclusive, in metres.
ALTITUDE_BANDS = (("<1km", 1_000.0), ("1-3km", 3_000.0), ("3-6km", 6_000.0), (">6km", math.inf))
UNKNOWN_ALTITUDE = "unknown"


def altitude_band(alt_m: float | None) -> str:
    if alt_m is None:
        return UNKNOWN_ALTITUDE
    for name, upper in ALTITUDE_BANDS:
        if alt_m < upper:
            return name
    return ALTITUDE_BANDS[-1][0]


def _honest_metrics(confusion: dict) -> dict:
    """Metrics that a majority-class guesser cannot flatter, all None with no targets.

    ``accuracy`` is over what the baseline committed on, so a predictor that
    says "jet" for every jet and "unknown" for the rest scores near 1.0 on a
    set that is mostly jets.  These count "unknown" as wrong and weigh every
    class present equally, so that predictor scores 1/n_classes instead.
    """
    sizes = {c: sum(confusion[c].values()) for c in TARGET_CLASSES}
    present = [c for c in TARGET_CLASSES if sizes[c]]
    total = sum(sizes.values())
    if not present:
        return {"balanced_accuracy": None, "majority_class": None, "majority_accuracy": None, "macro_f1": None}
    f1s = []
    for c in present:
        recall = confusion[c][c] / sizes[c]
        predicted_as = sum(confusion[t][c] for t in TARGET_CLASSES)
        precision = confusion[c][c] / predicted_as if predicted_as else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    majority = max(present, key=lambda c: sizes[c])
    return {
        "balanced_accuracy": round(sum(confusion[c][c] / sizes[c] for c in present) / len(present), 3),
        "majority_class": majority,
        "majority_accuracy": round(sizes[majority] / total, 3),
        "macro_f1": round(sum(f1s) / len(f1s), 3),
    }


def _confusion(rows: list[tuple[str, str]]) -> dict:
    """Confusion matrix plus headline numbers for ``(truth, predicted)`` pairs."""
    labels = list(TARGET_CLASSES) + [motion_classifier.UNKNOWN]
    confusion = {t: {p: 0 for p in labels} for t in TARGET_CLASSES}
    for truth, predicted in rows:
        confusion[truth][predicted if predicted in confusion[truth] else motion_classifier.UNKNOWN] += 1
    decided = [(t, p) for t, p in rows if p != motion_classifier.UNKNOWN]
    correct = sum(1 for t, p in decided if t == p)
    return {
        **_honest_metrics(confusion),
        "targets": len(rows),
        "decided": len(decided),
        "accuracy": round(correct / len(decided), 3) if decided else None,
        "coverage": round(len(decided) / len(rows), 3) if rows else None,
        "confusion": confusion,
    }


def build_card(rows: list[tuple[str, str, float | None]]) -> dict:
    """The scorecard body for ``(truth, predicted, alt_m)`` triples, one per target.

    Split out of ``scorecard`` so an offline run (scripts/classification_bench.py)
    scores its own pairs with exactly the arithmetic the live card uses.

    ``accuracy`` is over the targets the baseline committed on; ``coverage``
    is how many it committed on at all.  Both None with nothing to score.

    ``by_altitude`` repeats the confusion matrix, with the same targets /
    decided / accuracy, for each altitude band of the target's measured
    altitude.  Its purpose is to show whether motion separates a jet from a
    turboprop only at cruise: the two fly alike up high, and a turboprop's
    lower ceiling and climb are all that tells them apart below it.

    ``balanced_accuracy``, ``majority_class`` / ``majority_accuracy`` and
    ``macro_f1`` are over every target, "unknown" counting as wrong, so they
    can be compared with a model that always decides.  The by_altitude bands
    carry the same four.
    """
    overall = _confusion([(t, p) for t, p, _ in rows])
    confusion = overall["confusion"]
    per_class = {}
    for cls in TARGET_CLASSES:
        n = sum(confusion[cls].values())
        n_decided = n - confusion[cls][motion_classifier.UNKNOWN]
        predicted_as = sum(confusion[t][cls] for t in TARGET_CLASSES)
        per_class[cls] = {
            "targets": n,
            "recall": round(confusion[cls][cls] / n_decided, 3) if n_decided else None,
            "precision": round(confusion[cls][cls] / predicted_as, 3) if predicted_as else None,
        }
    by_altitude = {
        band: _confusion([(t, p) for t, p, alt in rows if altitude_band(alt) == band])
        for band in [name for name, _ in ALTITUDE_BANDS] + [UNKNOWN_ALTITUDE]
    }
    return {
        "targets": overall["targets"],
        "decided": overall["decided"],
        "accuracy": overall["accuracy"],
        "coverage": overall["coverage"],
        "balanced_accuracy": overall["balanced_accuracy"],
        "majority_class": overall["majority_class"],
        "majority_accuracy": overall["majority_accuracy"],
        "macro_f1": overall["macro_f1"],
        "per_class": per_class,
        "confusion": confusion,
        "by_altitude": by_altitude,
    }
