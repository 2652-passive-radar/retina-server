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


def _confusion(rows: list[tuple[str, str]]) -> dict:
    """Confusion matrix plus headline numbers for ``(truth, predicted)`` pairs."""
    labels = list(TARGET_CLASSES) + [motion_classifier.UNKNOWN]
    confusion = {t: {p: 0 for p in labels} for t in TARGET_CLASSES}
    for truth, predicted in rows:
        confusion[truth][predicted if predicted in confusion[truth] else motion_classifier.UNKNOWN] += 1
    decided = [(t, p) for t, p in rows if p != motion_classifier.UNKNOWN]
    correct = sum(1 for t, p in decided if t == p)
    return {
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
        "per_class": per_class,
        "confusion": confusion,
        "by_altitude": by_altitude,
    }
