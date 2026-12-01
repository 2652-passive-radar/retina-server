"""The learned classifier's trainer, on a synthetic dataset whose classes a feature separates."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import train_classifier as tc

# Aircraft per class: jets dominate as they do in the real export.
AIRCRAFT = {"jet": 60, "turboprop": 12, "piston": 12, "helicopter": 8}
WINDOWS = 6
# Class centre of vel_max_ms; noise is small against the gaps.
CENTRE = {"jet": 250.0, "turboprop": 120.0, "piston": 60.0, "helicopter": 15.0}
NEW_COLUMNS = (
    "delay_mean_us",
    "delay_min_us",
    "vel_mean_ms",
    "vel_std_ms",
    "vel_min_ms",
    "vel_max_ms",
    "abs_doppler_mean_hz",
)


def synthetic_rows(nodes=("nodeA", "nodeB"), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for cls, n in AIRCRAFT.items():
        for a in range(n):
            node = nodes[a % len(nodes)]
            for w in range(WINDOWS):
                vel = CENTRE[cls] + rng.normal(0, 5)
                rows.append(
                    {
                        "hex": f"{cls[:2]}{a:04d}",
                        "window_start_s": 60.0 * w,
                        "airframe": cls,
                        "label_share": 0.9,
                        "label_alt_m": 9000.0 if cls == "jet" else 1500.0,
                        "node": node,
                        "n_detections": 40,
                        "duration_s": 59.0,
                        "speed_floor_ms": vel * 0.9,
                        "snr_mean_db": 20.0 + rng.normal(0, 3),
                        "doppler_mean_hz": -vel * 2.0,
                        "vel_max_ms": vel,
                        "baseline_class": "jet" if vel > 100 else None,
                        "fc_hz": 195e6,
                    }
                )
    return rows


def write_dataset(path, rows, old_schema=False):
    path.mkdir(parents=True, exist_ok=True)
    for node in sorted({r["node"] for r in rows}):
        subset = [
            {k: v for k, v in r.items() if not (old_schema and k in NEW_COLUMNS)} for r in rows if r["node"] == node
        ]
        pq.write_table(pa.Table.from_pylist(subset), path / f"{node}.parquet")
    return path


@pytest.fixture(autouse=True)
def _one_thread():
    # HistGradientBoosting starts one OpenMP thread per core. Under pytest-xdist
    # every worker does that at once, the machine is oversubscribed many times
    # over, and the tests crawl past pytest-timeout, whose thread method then
    # kills the whole worker. One thread each keeps them fast and isolated.
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        yield


@pytest.fixture
def dataset(tmp_path):
    return write_dataset(tmp_path / "ds", synthetic_rows())


def load(path, **kwargs):
    defaults = {"min_label_share": 0.6, "min_detections": 10}
    return tc.select_rows(tc.load_dataset([str(path)]), **{**defaults, **kwargs})


class TestFeatureGuard:
    @pytest.mark.parametrize(
        "name", ["label_alt_m", "label_share", "majority_hex", "aircraft_type", "type_code", "hex", "node", "day"]
    )
    def test_a_label_side_column_is_refused(self, name):
        with pytest.raises(AssertionError, match=name):
            tc.assert_radar_only((*tc.FEATURES, name))

    def test_baseline_columns_are_refused(self):
        with pytest.raises(AssertionError):
            tc.assert_radar_only(("baseline_class",))

    def test_the_shipped_list_is_clean_and_has_the_new_features(self):
        tc.assert_radar_only(tc.FEATURES)
        assert set(NEW_COLUMNS) <= set(tc.FEATURES)

    def test_the_feature_matrix_applies_the_guard(self):
        with pytest.raises(AssertionError):
            tc.feature_matrix(load_data_stub(), (*tc.FEATURES, "label_alt_m"))


def load_data_stub():
    return {name: np.zeros(3) for name in (*tc.FEATURES, "label_alt_m")}


class TestSelection:
    def test_filters_on_share_detections_and_class(self, tmp_path):
        rows = synthetic_rows()
        rows[0]["label_share"] = 0.3
        rows[1]["n_detections"] = 3
        rows[2]["airframe"] = "glider"
        rows[3]["airframe"] = None
        path = write_dataset(tmp_path / "d", rows)
        assert len(load(path)["group"]) == len(rows) - 4

    def test_nodes_option(self, dataset):
        assert set(load(dataset, nodes=["nodeA"])["node"]) == {"nodeA"}

    def test_the_cap_samples_whole_aircraft(self, dataset):
        full = load(dataset)
        capped = load(dataset, max_rows_per_class=2 * WINDOWS)
        for cls in AIRCRAFT:
            rows = np.sum(capped["airframe"] == cls)
            assert rows == 2 * WINDOWS
            for g in set(capped["group"][capped["airframe"] == cls]):
                assert np.sum(capped["group"] == g) == np.sum(full["group"] == g)


class TestSplits:
    def test_group_kfold_never_shares_a_hex_between_folds(self, dataset):
        data = load(dataset)
        splits = tc.make_splits(data["group"])
        assert len(splits) == tc.N_FOLDS
        seen_in_test = set()
        for train, test in splits:
            assert not set(data["group"][train]) & set(data["group"][test])
            assert not seen_in_test & set(data["group"][test])
            seen_in_test |= set(data["group"][test])
        assert seen_in_test == set(data["group"])

    def test_holdout_node_keeps_that_node_out_of_training(self, dataset):
        data = load(dataset)
        ((train, test),) = tc.make_splits(data["group"], "nodeB", data["node"])
        assert set(data["node"][test]) == {"nodeB"}
        assert "nodeB" not in set(data["node"][train])
        assert len(train) + len(test) == len(data["group"])

    def test_an_unknown_holdout_node_is_an_error(self, dataset):
        data = load(dataset)
        with pytest.raises(SystemExit):
            tc.make_splits(data["group"], "nodeZ", data["node"])


class TestTraining:
    def test_it_beats_the_majority_baseline_on_balanced_accuracy(self, dataset):
        result = tc.evaluate(load(dataset), with_importance=False)
        for card in (result["window_card"], result["aircraft_card"]):
            assert card["majority_class"] == "jet"
            assert card["balanced_accuracy"] > 0.9
            assert card["balanced_accuracy"] > 2 * 0.25
        assert result["window_card"]["targets"] == len(load(dataset)["group"])
        assert result["aircraft_card"]["targets"] == sum(AIRCRAFT.values())

    def test_the_baseline_is_scored_on_the_same_rows(self, dataset):
        result = tc.evaluate(load(dataset), with_importance=False)
        window, aircraft = result["baseline"]
        assert window["targets"] == result["window_card"]["targets"]
        assert aircraft["balanced_accuracy"] <= 0.25

    def test_holdout_node_scores_only_that_node(self, dataset):
        data = load(dataset)
        result = tc.evaluate(data, "nodeB", with_importance=False)
        assert set(data["node"][result["tested_idx"]]) == {"nodeB"}
        assert result["window_card"]["balanced_accuracy"] > 0.9

    def test_importance_ranks_the_separating_feature_first(self, dataset):
        result = tc.evaluate(load(dataset))
        top = {name for name, _, _ in result["importances"][:5]}
        assert top & {"vel_max_ms", "speed_floor_ms", "doppler_mean_hz"}

    def test_old_schema_files_run_with_the_new_features_missing(self, tmp_path):
        path = write_dataset(tmp_path / "old", synthetic_rows(), old_schema=True)
        data = load(path)
        assert np.isnan(data["delay_mean_us"]).all()
        result = tc.evaluate(data, with_importance=False)
        assert result["window_card"]["balanced_accuracy"] > 0.9


class TestCli:
    def test_end_to_end_writes_the_outputs(self, dataset, tmp_path, capsys):
        out = tmp_path / "out"
        rc = tc.main([str(dataset), "--out-dir", str(out), "--save-model"])
        text = capsys.readouterr().out
        assert rc == 0
        assert "features (" in text and "MOTION BASELINE" in text and "permutation importance" in text
        assert "per-class recall" in text
        metrics = json.loads((out / "metrics.json").read_text())
        assert metrics["features"] == list(tc.FEATURES)
        assert metrics["aircraft"]["balanced_accuracy"] > 0.9
        oof = pq.read_table(out / "oof_predictions.parquet")
        assert {"group", "window_start_s", "true_class", "predicted_class", "proba_jet"} <= set(oof.column_names)
        assert oof.num_rows == len(load(dataset)["group"])
        assert (out / "feature_importance.csv").read_text().startswith("feature,")
        import joblib

        model = joblib.load(out / "model.joblib")
        assert list(model.classes_) == sorted(AIRCRAFT)
        assert json.loads((out / "model_features.json").read_text())["features"] == list(tc.FEATURES)

    def test_nothing_to_train_on_is_a_clear_exit(self, dataset, capsys):
        assert tc.main([str(dataset), "--min-label-share", "0.99"]) == 1
        assert "no labelled windows" in capsys.readouterr().out


class TestExcludeFeatures:
    def test_an_ablation_drops_the_named_features_everywhere(self, dataset, tmp_path, monkeypatch):
        # main() rebinds the module's FEATURES; the monkeypatch puts it back.
        monkeypatch.setattr(tc, "FEATURES", tc.FEATURES)
        out = tmp_path / "ablate"
        rc = tc.main(
            [
                str(dataset),
                "--out-dir",
                str(out),
                "--save-model",
                "--no-importance",
                "--exclude-features",
                "vel_max_ms,speed_floor_ms",
            ]
        )
        assert rc == 0
        saved = json.loads((out / "model_features.json").read_text())["features"]
        assert "vel_max_ms" not in saved and "speed_floor_ms" not in saved
        assert "snr_mean_db" in saved

    def test_an_unknown_feature_name_is_refused(self, dataset, monkeypatch, capsys):
        monkeypatch.setattr(tc, "FEATURES", tc.FEATURES)
        assert tc.main([str(dataset), "--exclude-features", "not_a_feature"]) == 2
        assert "not_a_feature" in capsys.readouterr().out
