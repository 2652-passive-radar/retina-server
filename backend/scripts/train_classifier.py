#!/usr/bin/env python3
"""Train the first learned airframe classifier on a converted detection-export dataset.

Reads the Parquet scripts/convert_detection_export.py writes (files or directories
of them), keeps the windows whose aircraft carries one of the classes the scorecard
knows, and fits a gradient-boosted tree on radar-only features.  Nothing that came
from the label side (ADS-B altitude, the type, the hex, the node, the motion
baseline's verdict) is ever a feature: FEATURES is the whole list, printed at the
start, and an assert refuses a label-side name in it.

Evaluation is by the scorecard's own arithmetic (services.scorecard_card.build_card),
per window and per aircraft, beside the motion baseline scored on the same rows.
Accuracy alone flatters a model on this data (most aircraft are jets), so the
headline numbers are balanced accuracy and macro F1 against the majority baseline.

Splits keep every window of one aircraft on one side, because the windows of a
track are not independent:

  * default: 5-fold GroupKFold by hex, out-of-fold predictions for every window;
  * ``--holdout-node N``: train on every other node, test on N, which shows whether
    the model carries across sites.

Runs on numpy, pyarrow and scikit-learn alone, so it works on a laptop with
``pip install numpy pyarrow scikit-learn`` beside a checkout of this repo.

Usage:  python scripts/train_classifier.py dataset --out-dir model_out
        python scripts/train_classifier.py dataset --holdout-node ndec81bwl2c37z2 --out-dir model_out
"""

import argparse
import csv
import inspect
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import sklearn  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

from scripts import classification_report  # noqa: E402
from services import classification_columns as cols  # noqa: E402
from services import scorecard_card  # noqa: E402
from services.target_identity import TARGET_CLASSES  # noqa: E402

SEED = 0
N_FOLDS = 5
DEFAULT_MIN_LABEL_SHARE = 0.6
DEFAULT_MIN_DETECTIONS = 10
# Permutation importance is scored on at most this many test rows per fold; a
# fold's worth of windows is far more than the ranking needs.
IMPORTANCE_ROWS_PER_FOLD = 20_000

# Radar-only: everything here is computed from detections alone.  The Task 2
# columns (delay_*, vel_*, abs_doppler_mean_hz) are absent from files converted
# before they existed and read as NaN, which the model handles natively.
FEATURES = (
    "speed_floor_ms",
    "n_detections",
    "duration_s",
    "doppler_mean_hz",
    "doppler_std_hz",
    "doppler_min_hz",
    "doppler_max_hz",
    "abs_doppler_mean_hz",
    "vel_mean_ms",
    "vel_std_ms",
    "vel_min_ms",
    "vel_max_ms",
    "doppler_rate_hz_s",
    "delay_rate_us_s",
    "delay_mean_us",
    "delay_min_us",
    "rr_consistency_ms",
    "snr_mean_db",
    "snr_max_db",
    "snr_std_db",
    *cols.COMB_COLUMNS,
    "fc_hz",
)

# Label-side or identity columns: they either are the answer, come from the ADS-B
# the label came from, or let a model memorise an aircraft, a site or a day.
FORBIDDEN_FEATURES = frozenset(
    {
        "label_alt_m",
        "label_share",
        "label_reason",
        "label_source",
        "majority_hex",
        "aircraft_type",
        "aircraft_class",
        "type_code",
        "airframe",
        "hex",
        "group",
        "object_id",
        "track_id",
        "node",
        "node_ids",
        "day",
        "world",
        "tx_callsign",
        "config_version",
        "alt_m",
        "median_alt_m",
    }
)


def assert_radar_only(features) -> None:
    bad = [f for f in features if f in FORBIDDEN_FEATURES or f.startswith("baseline_")]
    assert not bad, f"label-side or identity columns cannot be features: {bad}"


assert_radar_only(FEATURES)

# Read when present, never fed to the model: scoring, splitting and sampling only.
META_FLOATS = ("window_start_s", "label_share", "n_detections", "label_alt_m")
META_STRINGS = ("airframe", "baseline_class", "node")


def _parquet_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.rglob("*.parquet") if not p.name.startswith("."))
    return [path] if path.is_file() else []


def _float_column(table: pa.Table, name: str) -> np.ndarray:
    if name not in table.column_names:
        return np.full(table.num_rows, np.nan)
    return table.column(name).cast(pa.float64()).to_numpy(zero_copy_only=False).astype(np.float64)


def _string_column(table: pa.Table, name: str) -> np.ndarray:
    if name not in table.column_names:
        return np.full(table.num_rows, "", dtype=object)
    return np.array([v if v is not None else "" for v in table.column(name).to_pylist()], dtype=object)


def load_dataset(paths: list[str]) -> dict[str, np.ndarray]:
    """Every row of every Parquet under ``paths`` as column arrays; features NaN where absent."""
    parts = []
    for raw in paths:
        files = _parquet_files(Path(raw))
        if not files:
            raise SystemExit(f"{raw}: no Parquet files found")
        for f in files:
            table = pq.read_table(f)
            part = {name: _float_column(table, name) for name in {*FEATURES, *META_FLOATS}}
            part.update({name: _string_column(table, name) for name in META_STRINGS})
            group = "hex" if "hex" in table.column_names else "group" if "group" in table.column_names else "object_id"
            part["group"] = _string_column(table, group)
            if "node" not in table.column_names:
                part["node"] = _string_column(table, "node_ids")
            parts.append(part)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def select_rows(data, min_label_share, min_detections, nodes=None, max_rows_per_class=None) -> dict[str, np.ndarray]:
    """The labelled windows worth training on; with a cap, whole aircraft are dropped, never rows."""
    keep = np.isin(data["airframe"], list(TARGET_CLASSES))
    # A file with no such column reads NaN here, and NaN passes: nothing to filter on.
    keep &= ~(data["label_share"] < min_label_share)
    keep &= ~(data["n_detections"] < min_detections)
    if nodes:
        keep &= np.isin(data["node"], list(nodes))
    chosen = {k: v[keep] for k, v in data.items()}
    if max_rows_per_class:
        chosen = _cap_per_class(chosen, max_rows_per_class)
    return chosen


def _cap_per_class(data, cap) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    keep = np.zeros(len(data["group"]), dtype=bool)
    for cls in np.unique(data["airframe"]):
        in_class = data["airframe"] == cls
        groups, counts = np.unique(data["group"][in_class], return_counts=True)
        taken = 0
        for i in rng.permutation(len(groups)):
            if taken >= cap:
                break
            keep |= in_class & (data["group"] == groups[i])
            taken += counts[i]
    return {k: v[keep] for k, v in data.items()}


def feature_matrix(data, features=None) -> np.ndarray:
    features = FEATURES if features is None else features
    assert_radar_only(features)
    x = np.column_stack([data[f] for f in features])
    # A bare inf would split a histogram bin on a value no node produced.
    x[~np.isfinite(x)] = np.nan
    return x


def fit(x, y):
    """A pipeline of (drop the columns this training set never measured, boosted trees).

    scikit-learn's histogram binning raises on a column that is NaN throughout, and
    a dataset converted before the delay and velocity features existed has several
    such columns, as does a node whose comb never fired.  The pipeline keeps the
    full-width input so the test rows and permutation importance use it unchanged.
    """
    measured = np.flatnonzero(np.isfinite(x).any(axis=0))
    kwargs = {"random_state": SEED, "max_iter": 200}
    has_class_weight = "class_weight" in inspect.signature(HistGradientBoostingClassifier).parameters
    if has_class_weight:
        kwargs["class_weight"] = "balanced"
    model = Pipeline(
        [
            ("measured", ColumnTransformer([("keep", "passthrough", measured.tolist())])),
            ("trees", HistGradientBoostingClassifier(**kwargs)),
        ]
    )
    if has_class_weight:
        return model.fit(x, y)
    return model.fit(x, y, trees__sample_weight=compute_sample_weight("balanced", y))


def predict_proba(model, x, classes) -> np.ndarray:
    """Probabilities in ``classes`` order, zero for a class the training rows never held."""
    out = np.zeros((len(x), len(classes)))
    seen = model.predict_proba(x)
    for column, cls in enumerate(model.classes_):
        out[:, classes.index(cls)] = seen[:, column]
    return out


def make_splits(groups, holdout_node=None, nodes=None):
    """``[(train_idx, test_idx)]``: GroupKFold by aircraft, or train-elsewhere / test-on-one-node."""
    if holdout_node is not None:
        test = np.flatnonzero(nodes == holdout_node)
        train = np.flatnonzero(nodes != holdout_node)
        if not len(test) or not len(train):
            raise SystemExit(f"--holdout-node {holdout_node}: {len(test)} test rows, {len(train)} training rows")
        return [(train, test)]
    n_splits = min(N_FOLDS, len(np.unique(groups)))
    if n_splits < 2:
        raise SystemExit("need at least two aircraft to split")
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(splitter.split(np.zeros(len(groups)), groups=groups))


def _alt(values):
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else None


def aircraft_predictions(groups, proba, truth, alt, classes):
    """One row per aircraft: its mean window probabilities, the argmax and its altitude."""
    uniq, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    summed = np.zeros((len(uniq), len(classes)))
    np.add.at(summed, inverse, proba)
    counts = np.bincount(inverse, minlength=len(uniq))
    mean = summed / counts[:, None]
    pred = np.array(classes, dtype=object)[mean.argmax(axis=1)]
    alts = [_alt(alt[inverse == i]) for i in range(len(uniq))]
    return uniq, truth[first], pred, alts, mean


def recall_unknown_wrong(card) -> dict:
    return {
        c: round(row[c] / n, 3) if (n := sum(row.values())) else None
        for c, row in ((c, card["confusion"][c]) for c in TARGET_CLASSES)
    }


def baseline_cards(data, idx):
    """The motion baseline's window and one-vote-per-aircraft cards on rows ``idx``, or None without its column."""
    if not np.any(data["baseline_class"][idx] != ""):
        return None
    rows = [
        {
            cols.GROUP_COLUMN: data["group"][i],
            cols.LABEL_COLUMN: data["airframe"][i],
            "baseline_class": data["baseline_class"][i] or None,
            "label_alt_m": None if np.isnan(data["label_alt_m"][i]) else float(data["label_alt_m"][i]),
        }
        for i in idx
    ]
    return (
        scorecard_card.build_card(classification_report.window_triples(rows)),
        scorecard_card.build_card(classification_report.vote_per_target(rows)),
    )


def importances(fitted, x, y, rng) -> list[tuple[str, float, float]]:
    """Permutation importance by balanced accuracy, averaged over the folds' own test rows."""
    per_fold = []
    for model, test in fitted:
        take = test if len(test) <= IMPORTANCE_ROWS_PER_FOLD else rng.choice(test, IMPORTANCE_ROWS_PER_FOLD, False)
        result = permutation_importance(
            model, x[take], y[take], scoring="balanced_accuracy", n_repeats=3, random_state=SEED
        )
        per_fold.append(result.importances_mean)
    mean = np.mean(per_fold, axis=0)
    spread = np.std(per_fold, axis=0)
    return sorted(zip(FEATURES, mean.tolist(), spread.tolist()), key=lambda r: -r[1])


def evaluate(data, holdout_node=None, with_importance=True) -> dict:
    """Fit on each split's training rows and score its test rows; everything the printout and the files need."""
    classes = sorted(set(data["airframe"]))
    x = feature_matrix(data)
    y = data["airframe"]
    splits = make_splits(data["group"], holdout_node, data["node"])
    proba = np.full((len(y), len(classes)), np.nan)
    fitted = []
    for train, test in splits:
        model = fit(x[train], y[train])
        proba[test] = predict_proba(model, x[test], classes)
        fitted.append((model, test))
    tested = np.flatnonzero(~np.isnan(proba[:, 0]))
    predicted = np.array(classes, dtype=object)[proba[tested].argmax(axis=1)]
    window_card = scorecard_card.build_card(
        [
            (t, p, None if np.isnan(a) else float(a))
            for t, p, a in zip(y[tested], predicted, data["label_alt_m"][tested])
        ]
    )
    uniq, truth, pred, alts, _ = aircraft_predictions(
        data["group"][tested], proba[tested], y[tested], data["label_alt_m"][tested], classes
    )
    aircraft_card = scorecard_card.build_card(list(zip(truth, pred, alts)))
    result = {
        "classes": classes,
        "tested_idx": tested,
        "proba": proba[tested],
        "predicted": predicted,
        "window_card": window_card,
        "aircraft_card": aircraft_card,
        "baseline": baseline_cards(data, tested),
        "n_aircraft": len(uniq),
        "folds": len(splits),
    }
    if with_importance:
        result["importances"] = importances(fitted, x, y, np.random.default_rng(SEED))
    return result


def print_result(result, holdout_node) -> None:
    mode = (
        f"train elsewhere, test on node {holdout_node}" if holdout_node else f"{result['folds']}-fold GroupKFold by hex"
    )
    print(f"\nevaluation: {mode}; {len(result['tested_idx'])} test windows, {result['n_aircraft']} aircraft")
    classification_report.print_card("MODEL, per window", result["window_card"])
    classification_report.print_card("MODEL, one vote per aircraft (mean probability)", result["aircraft_card"])
    if result["baseline"]:
        classification_report.print_card("MOTION BASELINE, same rows, per window", result["baseline"][0])
        classification_report.print_card("MOTION BASELINE, same rows, one vote per aircraft", result["baseline"][1])
    for title, card in (("per window", result["window_card"]), ("per aircraft", result["aircraft_card"])):
        print(f"\nper-class recall, {title} (correct / all targets of the class; unknown counts as wrong)")
        for cls, recall in recall_unknown_wrong(card).items():
            n = card["per_class"][cls]["targets"]
            if n:
                print(f"  {cls:<12}{recall:>7}  ({n} targets)")
    if "importances" in result:
        print("\npermutation importance (drop in balanced accuracy when shuffled), top 15")
        for name, mean, spread in result["importances"][:15]:
            print(f"  {name:<26}{mean:>9.4f} +/- {spread:.4f}")


def write_outputs(out_dir: Path, data, result, args, final_model=None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "sklearn": sklearn.__version__,
        "features": list(FEATURES),
        "classes": result["classes"],
        "holdout_node": args.holdout_node,
        "min_label_share": args.min_label_share,
        "min_detections": args.min_detections,
        "windows": result["window_card"],
        "aircraft": result["aircraft_card"],
        "baseline_windows": result["baseline"][0] if result["baseline"] else None,
        "baseline_aircraft": result["baseline"][1] if result["baseline"] else None,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if "importances" in result:
        with open(out_dir / "feature_importance.csv", "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["feature", "importance_mean", "importance_std"])
            writer.writerows(result["importances"])
    idx = result["tested_idx"]
    table = {
        "group": data["group"][idx].tolist(),
        "window_start_s": data["window_start_s"][idx].tolist(),
        "true_class": data["airframe"][idx].tolist(),
        "predicted_class": result["predicted"].tolist(),
    }
    for column, cls in enumerate(result["classes"]):
        table[f"proba_{cls}"] = result["proba"][:, column].tolist()
    pq.write_table(pa.table(table), out_dir / "oof_predictions.parquet")
    if final_model is not None:
        import joblib

        joblib.dump(final_model, out_dir / "model.joblib")
        (out_dir / "model_features.json").write_text(
            json.dumps({"features": list(FEATURES), "classes": result["classes"]})
        )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="Parquet files or directories of them, as the converter writes them")
    p.add_argument("--min-label-share", type=float, default=DEFAULT_MIN_LABEL_SHARE)
    p.add_argument("--min-detections", type=int, default=DEFAULT_MIN_DETECTIONS)
    p.add_argument("--nodes", nargs="+", help="only these nodes")
    p.add_argument("--holdout-node", help="train on the other nodes and test on this one, instead of GroupKFold")
    p.add_argument(
        "--max-rows-per-class", type=int, help="quick runs: sample whole aircraft up to about this many rows"
    )
    p.add_argument("--out-dir", type=Path, help="write metrics.json, feature_importance.csv, oof_predictions.parquet")
    p.add_argument("--save-model", action="store_true", help="with --out-dir: also fit on all rows, write model.joblib")
    p.add_argument("--no-importance", action="store_true", help="skip permutation importance")
    p.add_argument(
        "--exclude-features",
        help="comma separated features to leave out, for ablations (e.g. delay_mean_us,delay_min_us)",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.exclude_features:
        # Rebinding the module constant, rather than threading a list through
        # every helper, keeps one feature list for loading, fitting, importance
        # and the saved model.
        global FEATURES
        drop = {f.strip() for f in args.exclude_features.split(",") if f.strip()}
        unknown = drop - set(FEATURES)
        if unknown:
            print(f"unknown features in --exclude-features: {', '.join(sorted(unknown))}")
            return 2
        FEATURES = tuple(f for f in FEATURES if f not in drop)
    print(f"scikit-learn {sklearn.__version__}")
    print(f"features ({len(FEATURES)}): {', '.join(FEATURES)}")
    data = select_rows(
        load_dataset(args.paths), args.min_label_share, args.min_detections, args.nodes, args.max_rows_per_class
    )
    n = len(data["group"])
    if not n:
        print("no labelled windows survive the filters")
        return 1
    counts = {c: int(np.sum(data["airframe"] == c)) for c in sorted(set(data["airframe"]))}
    aircraft = {c: len(set(data["group"][data["airframe"] == c])) for c in counts}
    print(
        f"{n} windows; per class (windows / aircraft): " + ", ".join(f"{c} {counts[c]}/{aircraft[c]}" for c in counts)
    )
    if len(counts) < 2:
        print("only one class present: nothing to learn")
        return 1
    result = evaluate(data, args.holdout_node, with_importance=not args.no_importance)
    print_result(result, args.holdout_node)
    if args.out_dir:
        final = fit(feature_matrix(data), data["airframe"]) if args.save_model else None
        write_outputs(args.out_dir, data, result, args, final)
        print(f"\nwrote results to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
