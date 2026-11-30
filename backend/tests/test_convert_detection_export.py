"""The detection-export converter, and the light imports it depends on."""

import csv
import math
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import classification_report
from scripts import convert_detection_export as conv
from services import aircraft_db, target_identity

BACKEND = Path(__file__).resolve().parent.parent

LIGHT_MODULES = (
    "services.motion_classifier",
    "services.comb_features",
    "services.target_identity",
    "services.aircraft_db",
    "services.id_utils",
    "services.classification_columns",
    "services.scorecard_card",
)
HEAVY = ("retina_analytics", "retina_simulation", "fastapi", "sqlalchemy", "core")


class TestLightImports:
    @pytest.mark.parametrize("module", LIGHT_MODULES)
    def test_imports_without_the_server_dependencies(self, module):
        # A None entry in sys.modules makes any import of that name raise, so a
        # module that reaches for the server's stack fails here, whether or not
        # the stack is installed in this environment.
        code = textwrap.dedent(
            f"""
            import sys
            for name in {HEAVY!r}:
                sys.modules[name] = None
            import {module}
            loaded = [m for m in sys.modules if m.split(".")[0] in {HEAVY!r} and sys.modules[m] is not None]
            assert not loaded, loaded
            """
        )
        run = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr

    @pytest.mark.parametrize("script", ("convert_detection_export", "classification_report"))
    def test_the_offline_scripts_run_without_the_server_dependencies(self, script):
        code = textwrap.dedent(
            f"""
            import runpy, sys
            for name in {HEAVY!r}:
                sys.modules[name] = None
            sys.argv = ["{script}", "--help"]
            try:
                runpy.run_path("scripts/{script}.py", run_name="__main__")
            except SystemExit as exc:
                assert exc.code in (0, None), exc.code
            """
        )
        run = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr

    def test_the_local_haversine_matches_the_servers(self):
        from services import geo, motion_classifier

        assert motion_classifier.haversine_km(51.4, -0.1, 52.2, 0.1) == geo.haversine_km(51.4, -0.1, 52.2, 0.1)
        assert motion_classifier.haversine_km(0, 0, 0, 0) == 0.0


# ---------------------------------------------------------------------------
# The converter, on a small synthetic export.

FC_HZ = 204.64e6
LAMBDA_M = 299_792_458.0 / FC_HZ
EXCLUDED = "ndej2abgimt4t8q"
DAY1, DAY2 = "2026-11-01", "2026-11-02"
JET_DOPPLER_HZ = -300.0
PROP_DOPPLER_HZ = -150.0
DETECTION_FIELDS = (
    "frame_ts_ms",
    "detection_index",
    "delay_us",
    "doppler_hz",
    "snr_db",
    "adsb_hex",
    "adsb_alt_baro",
    "claim_hex",
    "aircraft_type",
    "aircraft_class",
    "aircraft_type_source",
)


def day_start_ms(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)


class Frames:
    """Builds a day of frames: each added detection lands in its frame with the next index there."""

    def __init__(self, day: str, n_frames: int):
        self.t0 = day_start_ms(day)
        self.rows: list[dict] = []
        self.labels: list[dict] = []
        self.count = [0] * n_frames
        self.n_frames = n_frames

    def add(self, frame, delay, doppler, snr, track_id=None, **tags):
        ts = self.t0 + frame * 500
        row = {f: None for f in DETECTION_FIELDS}
        row.update(frame_ts_ms=ts, detection_index=self.count[frame], delay_us=delay, doppler_hz=doppler, snr_db=snr)
        row.update(tags)
        self.count[frame] += 1
        self.rows.append(row)
        if track_id is not None:
            self.labels.append({"frame_ts_ms": ts, "detection_index": row["detection_index"], "track_id": track_id})

    def detections_table(self, node: str) -> pa.Table:
        rows = sorted(self.rows, key=lambda r: (r["frame_ts_ms"], r["detection_index"]))
        data = {f: [r[f] for r in rows] for f in DETECTION_FIELDS}
        n = len(rows)
        data.update(node=[node] * n, tx_callsign=["WXYZ"] * n, fc_hz=[FC_HZ] * n, cpi_s=[0.5] * n)
        data["config_version"] = ["v7"] * n
        return pa.table(data)


def add_jet(fr, track_id=1, hex_code="a00001", frames=300, tag_rate=1.0):
    for k in range(frames):
        # Past every other delay in the day, so nothing of another track's sits at the jet's.
        delay = 1600.0 + 1.465 * (k * 0.5)
        tag = {"adsb_hex": hex_code, "adsb_alt_baro": 35000.0} if (k % 10) < tag_rate * 10 else {}
        fr.add(
            k,
            delay,
            JET_DOPPLER_HZ + 0.1 * math.sin(k),
            25.0,
            track_id,
            aircraft_type="B738",
            aircraft_class="narrowbody",
            aircraft_type_source="adsb_hex_lookup",
            **tag,
        )


def add_turboprop(fr, track_id=2, hex_code="a00002", frames=300):
    for k in range(frames):
        delay = 120.0 + 1.0 * (k * 0.5)
        fr.add(
            k,
            delay,
            PROP_DOPPLER_HZ,
            22.0,
            track_id,
            claim_hex=hex_code,
            aircraft_type="DH8D",
            aircraft_class="regional",
            aircraft_type_source="claim",
        )
        for line in (-2, -1, 1, 2):
            fr.add(k, delay + 0.02 * line, PROP_DOPPLER_HZ + 102.0 * line, 14.0)


def add_chance(fr, track_id=3, frames=300):
    hexes = ["c00001", "c00002", "c00003", "c00004", "c00005"]
    for k in range(frames):
        fr.add(
            k,
            300.0 + 0.5 * k,
            -50.0,
            12.0,
            track_id,
            adsb_hex=hexes[k % 5],
            adsb_alt_baro=2000.0,
            aircraft_type="C172",
            aircraft_class="light_GA",
            aircraft_type_source="adsb_hex_lookup",
        )


def add_untagged(fr, track_id=4, frames=300):
    for k in range(frames):
        fr.add(k, 700.0 + 0.2 * k, 80.0, 10.0, track_id)


def add_clutter(fr, per_frame=5, seed=0):
    rng = np.random.default_rng(seed)
    for k in range(fr.n_frames):
        for _ in range(per_frame):
            fr.add(k, float(rng.uniform(900, 1500)), float(rng.uniform(-500, 500)), float(rng.uniform(6, 12)))


def write_node_day(root: Path, tracks: Path | None, node: str, day: str, fr: Frames):
    det_dir = root / "detections" / f"node={node}"
    det_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(fr.detections_table(node), det_dir / f"{day}.parquet")
    if tracks is not None:
        lab_dir = tracks / f"node={node}" / "labels"
        lab_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(fr.labels), lab_dir / f"{day}.parquet")


@pytest.fixture
def export(tmp_path):
    """Two real nodes over two days, plus an excluded chance-tag node."""
    root, tracks = tmp_path / "export", tmp_path / "tracks"
    big = Frames(DAY1, 300)
    add_jet(big)
    add_turboprop(big)
    add_chance(big)
    add_untagged(big)
    add_clutter(big)
    write_node_day(root, tracks, "nodeA", DAY1, big)
    second = Frames(DAY2, 140)
    add_jet(second, frames=140)
    write_node_day(root, tracks, "nodeA", DAY2, second)
    other = Frames(DAY1, 200)
    add_jet(other, hex_code="b00001", frames=200)
    add_clutter(other, seed=1)
    write_node_day(root, tracks, "nodeB", DAY1, other)
    bad = Frames(DAY1, 100)
    add_jet(bad, hex_code="d00001", frames=100)
    write_node_day(root, tracks, EXCLUDED, DAY1, bad)
    with open(root / "nodes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node", "tagged_share"])
        w.writerows([["nodeA", 0.5], ["nodeB", 0.05], [EXCLUDED, 0.9]])
    return root, tracks, tmp_path / "out"


def convert(export, *extra):
    root, tracks, out = export
    argv = ["--export-dir", root, "--tracks-dir", tracks, "--out", out, *extra]
    return conv.main([str(a) for a in argv])


def read_out(out: Path, node="nodeA", day=DAY1) -> list[dict]:
    return pq.read_table(out / f"node={node}" / f"{day}.parquet").to_pylist()


def by_track(rows):
    out = {}
    for r in rows:
        out.setdefault(r["track_id"], []).append(r)
    return out


@pytest.fixture
def converted(export, capsys):
    assert convert(export) == 0
    return export[2], capsys.readouterr().out


class TestClassMapping:
    @pytest.mark.parametrize(
        "type_code, aircraft_class, expected",
        [
            ("B738", "narrowbody", "jet"),
            ("B738", None, None),
            (None, "widebody", "jet"),
            (None, "bizjet", "jet"),
            (None, "turboprop", "turboprop"),
            (None, "light_GA", "piston"),
            (None, "helicopter", "helicopter"),
            # The type code beats the class it sits beside.
            ("DH8D", "narrowbody", "turboprop"),
            ("C172", "narrowbody", "piston"),
            ("R44", "light_GA", "helicopter"),
            ("DRON", "unknown", "drone"),
            # Regional is a jet or a turboprop: only the type decides.
            ("AT72", "regional", "turboprop"),
            ("SF34", "regional", "turboprop"),
            (None, "regional", None),
            (None, "military_transport", None),
            (None, "unknown", None),
            ("GLID", "light_GA", "other"),
        ],
    )
    def test_the_type_code_then_the_class(self, type_code, aircraft_class, expected):
        assert conv.map_airframe(type_code, aircraft_class) == expected

    def test_the_registry_type_table_decides_when_there_is_one(self, tmp_path, monkeypatch):
        registry = tmp_path / "aircraft.sqlite"
        aircraft_db.build("", {"E190": ["EMBRAER 190", "L2J", "M"], "XX99": ["ODD", "L2-", "M"]}, registry)
        monkeypatch.setenv("AIRCRAFT_DB_PATH", str(registry))
        aircraft_db._reset_for_tests()
        try:
            assert conv.map_airframe("E190", "regional") == "jet"
            # A fixed-wing type with no engine letter leaves the decision to the class.
            assert conv.map_airframe("XX99", "light_GA") == "piston"
        finally:
            aircraft_db._reset_for_tests()

    def test_every_blade_counted_type_has_a_class(self):
        assert set(target_identity._BLADE_TYPE_CLASS) == set(target_identity.BLADES)


class TestConversion:
    def test_the_excluded_node_is_skipped(self, converted):
        out, text = converted
        assert not (out / f"node={EXCLUDED}").exists()
        assert f"{EXCLUDED}: excluded" in text
        assert (out / "node=nodeA" / f"{DAY1}.parquet").exists() and (out / "node=nodeB" / f"{DAY1}.parquet").exists()

    def test_the_output_carries_every_shared_column_then_the_extras(self, converted):
        out, _ = converted
        names = pq.read_schema(out / "node=nodeA" / f"{DAY1}.parquet").names
        shared = list(cols_module().ARCHIVE_COLUMNS)
        assert names[: len(shared)] == shared
        assert "label_alt_m" in names and "rr_consistency_ms" in names

    def test_a_jet_track_is_labelled_from_its_hex(self, converted):
        rows = by_track(read_out(converted[0]))["1"]
        assert {r["hex"] for r in rows} == {"a00001"}
        assert {(r["airframe"], r["label_source"], r["aircraft_type"], r["aircraft_class"]) for r in rows} == {
            ("jet", "hex", "B738", "narrowbody")
        }
        assert rows[0]["label_share"] == 1.0 and rows[0]["world"] == "real" and rows[0]["tx_callsign"] == "WXYZ"
        assert rows[0]["config_version"] == "v7" and rows[0]["fc_hz"] == FC_HZ

    def test_a_claim_labelled_track_says_so_and_the_type_beats_the_class(self, converted):
        rows = by_track(read_out(converted[0]))["2"]
        assert {(r["hex"], r["airframe"], r["label_source"], r["aircraft_class"]) for r in rows} == {
            ("a00002", "turboprop", "claim", "regional")
        }

    def test_the_chance_track_stays_unlabelled_but_is_kept(self, converted):
        rows = by_track(read_out(converted[0]))["3"]
        assert len(rows) == 3
        assert all(r["airframe"] is None and r["label_source"] is None for r in rows)
        assert all(r["hex"] == f"nodeA:{DAY1}:3" for r in rows)
        assert rows[0]["label_share"] == pytest.approx(0.2)
        assert rows[0]["label_alt_m"] is None

    def test_min_hex_share_sets_the_bar(self, export):
        convert(export, "--min-hex-share", "0.15")
        rows = by_track(read_out(export[2]))["3"]
        # Five hexes in rotation tie at 0.2 each: the lowest code wins, and the bar is met.
        assert all(r["airframe"] == "piston" and r["hex"].startswith("c0000") for r in rows)

    def test_an_untagged_track_is_unlabelled(self, converted):
        rows = by_track(read_out(converted[0]))["4"]
        assert all(r["airframe"] is None and r["label_share"] == 0.0 for r in rows)

    def test_clutter_and_comb_lines_make_no_rows(self, converted):
        rows = read_out(converted[0])
        assert set(by_track(rows)) == {"1", "2", "3", "4"}

    def test_windows_split_at_sixty_seconds(self, converted):
        rows = by_track(read_out(converted[0]))["1"]
        starts = [r["window_start_s"] for r in rows]
        assert [b - a for a, b in zip(starts, starts[1:])] == [60.0, 60.0]
        assert starts[0] == day_start_ms(DAY1) / 1000
        assert [r["n_detections"] for r in rows] == [120, 120, 60]
        assert [r["n_frames"] for r in rows] == [120, 120, 60]

    def test_window_s_is_honoured(self, export):
        convert(export, "--window-s", "30")
        assert len(by_track(read_out(export[2]))["1"]) == 5

    def test_the_speed_floor_is_lambda_times_the_largest_doppler_over_two(self, converted):
        for r in by_track(read_out(converted[0]))["1"]:
            assert r["speed_floor_ms"] == pytest.approx(
                LAMBDA_M * max(abs(r["doppler_min_hz"]), abs(r["doppler_max_hz"])) / 2
            )
            assert r["speed_floor_ms"] > 150
            assert r["alt_m"] is None and r["median_alt_m"] is None
            # A Doppler floor alone rules the slow classes out; it cannot commit to one.
            assert r["baseline_score_jet"] > 0.3 and r["baseline_score_piston"] == 0.0

    def test_track_features(self, converted):
        r = by_track(read_out(converted[0]))["1"][0]
        assert r["duration_s"] == pytest.approx(59.5)
        assert r["doppler_mean_hz"] == pytest.approx(JET_DOPPLER_HZ, abs=0.1)
        assert r["doppler_std_hz"] == pytest.approx(0.1 / math.sqrt(2), abs=0.02)
        assert r["doppler_min_hz"] < JET_DOPPLER_HZ < r["doppler_max_hz"]
        assert r["delay_rate_us_s"] == pytest.approx(1.465, abs=0.01)
        assert abs(r["doppler_rate_hz_s"]) < 0.1
        assert (r["snr_mean_db"], r["snr_max_db"], r["snr_std_db"]) == (25.0, 25.0, 0.0)

    def test_delay_and_velocity_features(self, converted):
        r = by_track(read_out(converted[0]))["1"][0]
        # The first window's delays run 1600 + 1.465 * t for t in 0..59.5 s, sampled each 0.5 s.
        assert r["delay_min_us"] == pytest.approx(1600.0)
        assert r["delay_mean_us"] == pytest.approx(1600.0 + 1.465 * 29.75, abs=0.01)
        half_lambda = LAMBDA_M / 2
        assert r["vel_mean_ms"] == pytest.approx(half_lambda * r["doppler_mean_hz"])
        assert r["vel_std_ms"] == pytest.approx(half_lambda * r["doppler_std_hz"])
        assert r["vel_min_ms"] == pytest.approx(half_lambda * r["doppler_min_hz"])
        assert r["vel_max_ms"] == pytest.approx(half_lambda * r["doppler_max_hz"])
        assert r["vel_min_ms"] < r["vel_mean_ms"] < r["vel_max_ms"] < 0
        assert r["abs_doppler_mean_hz"] == pytest.approx(-r["doppler_mean_hz"], abs=0.01)

    def test_the_new_features_come_after_the_existing_extras(self, converted):
        names = pq.read_schema(converted[0] / "node=nodeA" / f"{DAY1}.parquet").names
        assert names[-7:] == [
            "delay_mean_us",
            "delay_min_us",
            "vel_mean_ms",
            "vel_std_ms",
            "vel_min_ms",
            "vel_max_ms",
            "abs_doppler_mean_hz",
        ]
        assert names[-8] == "snr_std_db"

    def test_the_report_still_reads_a_file_without_them(self, converted, tmp_path, capsys):
        old = tmp_path / "old"
        old.mkdir()
        table = pq.read_table(converted[0] / "node=nodeA" / f"{DAY1}.parquet")
        pq.write_table(table.select(table.column_names[:-7]), old / "x.parquet")
        assert classification_report.main([str(old)]) == 0
        assert "motion baseline vs label" in capsys.readouterr().out

    def test_range_rate_consistency_follows_the_simulators_sign(self, converted):
        r = by_track(read_out(converted[0]))["1"][0]
        # 1.465 us/s of delay is 439 m/s of range rate, which is what -lambda * (-300 Hz) gives: a closing
        # target reads negative Doppler here only because its delay is growing, i.e. it is receding.
        assert r["rr_consistency_ms"] < 3.0
        assert r["rr_consistency_flipped_ms"] == pytest.approx(2 * 439, rel=0.01)

    def test_the_turboprop_comb_spacing_is_about_102_hz_and_the_jet_has_none(self, converted):
        prop = by_track(read_out(converted[0]))["2"]
        jet = by_track(read_out(converted[0]))["1"]
        for r in prop:
            assert r["comb_median_spacing_hz"] == pytest.approx(102.0, abs=3.0)
            assert r["comb_frac_frames"] == 1.0 and r["comb_median_n_lines"] == 4
        for r in jet:
            assert r["comb_frac_frames"] == 0.0 and r["comb_median_spacing_hz"] is None

    def test_lines_the_tracker_gave_to_another_track_are_not_comb(self, tmp_path):
        root, tracks = tmp_path / "e", tmp_path / "t"
        fr = Frames(DAY1, 120)
        add_turboprop(fr, frames=120)
        # Hand every line to a second track: the body's comb is then empty.
        owned = {(r["frame_ts_ms"], r["detection_index"]) for r in fr.labels}
        for row in fr.rows:
            key = (row["frame_ts_ms"], row["detection_index"])
            if key not in owned:
                fr.labels.append({"frame_ts_ms": key[0], "detection_index": key[1], "track_id": 99})
        write_node_day(root, tracks, "nodeA", DAY1, fr)
        convert((root, tracks, tmp_path / "out"))
        rows = by_track(read_out(tmp_path / "out"))["2"]
        assert all(r["comb_frac_frames"] == 0.0 for r in rows)

    def test_label_altitude_is_the_tags_in_metres_and_no_feature(self, converted):
        r = by_track(read_out(converted[0]))["1"][0]
        assert r["label_alt_m"] == pytest.approx(35000 * 0.3048)
        assert r["alt_m"] is None

    def test_a_node_day_without_labels_is_skipped_and_does_not_block_a_later_run(self, tmp_path, capsys):
        root, tracks, out = tmp_path / "e", tmp_path / "t", tmp_path / "out"
        fr = Frames(DAY1, 40)
        add_jet(fr, frames=40)
        write_node_day(root, None, "nodeA", DAY1, fr)
        convert((root, tracks, out))
        assert "no labels file" in capsys.readouterr().out and not out.exists()
        write_node_day(root, tracks, "nodeA", DAY1, fr)
        convert((root, tracks, out))
        assert (out / "node=nodeA" / f"{DAY1}.parquet").exists()

    def test_the_date_range_and_node_filters(self, export):
        convert(export, "--nodes", "nodeA", "--from", DAY2, "--to", DAY2)
        out = export[2]
        assert [p.name for p in out.rglob("*.parquet")] == [f"{DAY2}.parquet"]

    def test_min_tagged_share_drops_a_node(self, export, capsys):
        convert(export, "--min-tagged-share", "0.1")
        out = export[2]
        assert (out / "node=nodeA").exists() and not (out / "node=nodeB").exists()
        assert "nodeB: tagged_share" in capsys.readouterr().out

    def test_resume_skips_what_exists_until_overwrite(self, converted, export, capsys):
        out = converted[0]
        target = out / "node=nodeA" / f"{DAY1}.parquet"
        stamp = target.stat().st_mtime_ns
        convert(export)
        text = capsys.readouterr().out
        assert "already converted" in text and "0 node-days to convert" in text
        assert target.stat().st_mtime_ns == stamp
        convert(export, "--overwrite")
        assert target.stat().st_mtime_ns != stamp

    def test_the_summary_counts_rows_and_classes(self, converted):
        text = converted[1]
        assert "converted 4 node-days" in text or "converted 3 node-days" in text
        assert "labelled with a class the baseline predicts" in text
        assert "jet" in text and "turboprop" in text and "unlabelled" in text

    def test_workers_give_the_same_rows(self, export, tmp_path):
        convert(export)
        a = read_out(export[2])
        root, tracks, _ = export
        parallel = tmp_path / "par"
        convert((root, tracks, parallel), "--workers", "2")
        assert read_out(parallel) == a


def cols_module():
    from services import classification_columns

    return classification_columns


class TestReport:
    def test_the_report_runs_on_the_output(self, converted, capsys):
        rc = classification_report.main([str(converted[0])])
        out = capsys.readouterr().out
        assert rc == 0
        assert "motion baseline vs label, one vote per target (hex)" in out
        assert "label source hex" in out and "label source claim" in out
        assert "comb features per class" in out
        # Only the two labelled tracks of node A (and node B's jet) are scored; the chance track is not.
        assert "labelled with a class the baseline predicts" in out

    def test_label_source_claim_can_be_selected(self, converted, capsys):
        classification_report.main([str(converted[0]), "--label-source", "claim"])
        out = capsys.readouterr().out
        assert "label-source=claim" in out and "label source hex" not in out

    def test_altitude_bands_fall_back_to_the_label_side_altitude(self, converted, capsys):
        rows, _ = classification_report.load_rows([str(converted[0])])
        jet = next(r for r in rows if r["airframe"] == "jet")
        assert jet["alt_m"] is None and classification_report.band_alt_m(jet) == pytest.approx(10668.0)
        classification_report.main([str(converted[0])])
        out = capsys.readouterr().out
        assert ">6km: 2/" in out or ">6km: 3/" in out


def test_label_reasons():
    import importlib.util

    spec = importlib.util.spec_from_file_location("conv_reasons", BACKEND / "scripts" / "convert_detection_export.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    assert conv._label_reason(False, False, None) == "no_tag"
    assert conv._label_reason(True, False, None) == "low_share"
    assert conv._label_reason(True, True, None) == "class_unmapped"
    assert conv._label_reason(True, True, "other") == "class_unmapped"
    assert conv._label_reason(True, True, "jet") is None
