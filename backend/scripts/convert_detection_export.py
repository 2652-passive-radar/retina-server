#!/usr/bin/env python3
"""Turn the Offworld detection export into a classification dataset, one node-day at a time.

The export (see its README) is one Parquet file of detections per node per UTC
day, plus, once ``tools/make_tracks.py`` has run over some of them, a
``labels/<day>.parquet`` saying which detection belongs to which track.  This
reads both and writes the windowed rows scripts/classification_report.py reads,
in the columns services.classification_columns defines, so the report scores the
motion baseline against the export's aircraft labels unchanged.

Runs on numpy and pyarrow alone (plus this repo's ``backend/`` on the path): the
classification modules it uses import without the server's stack.

Per node-day:

  * detections are joined to their track on (frame_ts_ms, detection_index);
    detections on no track are never windowed, only used as comb candidates;
  * a track is labelled with the aircraft most of its detections carry (the
    node's own ADS-B tag, else the server's claim), when that share reaches
    ``--min-hex-share``; below it the rows are still written, unlabelled;
  * each track is cut into ``--window-s`` windows from its first frame, and each
    window gets one row: the Doppler-floor motion baseline, radar-only track
    features, and the rotor comb read from every detection of the frame that
    the tracker gave to no other track.

``label_alt_m`` (the tags' altitude) is label-side only and no feature reads
it.  No ADS-B value enters a feature column.

Output is ``out/node=<node>/<day>.parquet``; an existing file is skipped unless
``--overwrite``, so an interrupted run resumes.  A node-day with no labels file
writes nothing (tracks may simply not be built yet).

Usage:
  python scripts/convert_detection_export.py --export-dir export --tracks-dir tracks --out dataset \
      --nodes ndec81bwl2c37z2 --from 2026-11-01 --to 2026-11-07 --workers 4
"""

import argparse
import csv
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from services import classification_columns as cols  # noqa: E402
from services import motion_classifier, target_identity  # noqa: E402
from services.comb_features import NO_COMB, CombAccumulator, frame_comb  # noqa: E402
from services.target_identity import TARGET_CLASSES  # noqa: E402

DEFAULT_EXCLUDED_NODES = "ndej2abgimt4t8q,nde8hru75mgf5l8"
DEFAULT_MIN_HEX_SHARE = 0.6
DEFAULT_WINDOW_S = 60.0
FT_TO_M = 0.3048
POSITION_SOURCE = "single_node_doppler"

# frame_comb's own delay tolerance.  A comb line sits at the body's delay, so a
# detection further than this cannot be one and is dropped before the (slow,
# per-body) call: the result is identical to passing the whole frame.
COMB_DELAY_TOL_US = 1.0
# Bodies are expanded against their frames in blocks of about this many pairs,
# which bounds memory on a frame holding hundreds of clutter detections.
_PAIR_BLOCK = 2_000_000
_DEFAULT_BIN_HZ = 2.0

# The delay-versus-Doppler range-rate comparison is made over sub-spans this
# long: one slope over a minute averages away exactly the manoeuvres that make
# the two disagree, and a pair of consecutive frames is all quantisation noise
# (delay is reported to about 10 m).
_RR_CHUNK_S = 10.0
_RR_MIN_DETECTIONS = 4

C_M_S = motion_classifier.C_M_S

# Where the aircraft_class a detection carries decides the class: only when the
# type code did not.  Regional is deliberately absent (a regional jet or a
# turboprop; the type code decides), as are military_transport and unknown.
CLASS_FALLBACK = {
    "widebody": "jet",
    "narrowbody": "jet",
    "bizjet": "jet",
    "turboprop": "turboprop",
    "light_ga": "piston",
    "helicopter": "helicopter",
}

REQUIRED_DETECTION_COLUMNS = ("frame_ts_ms", "detection_index", "delay_us", "doppler_hz", "snr_db")
OPTIONAL_DETECTION_COLUMNS = (
    "adsb_hex",
    "adsb_alt_baro",
    "claim_hex",
    "aircraft_type",
    "aircraft_class",
    "aircraft_type_source",
    "tx_callsign",
    "fc_hz",
    "cpi_s",
    "config_version",
)

# Names a make_tracks version might have used for the labels file's columns.  The
# export README names the first of each; the rest are guesses a rename would
# most likely land on, tried case-insensitively.
LABEL_COLUMN_ALIASES = {
    "frame_ts_ms": ("frame_ts_ms", "frame_ts", "ts_ms", "timestamp_ms"),
    "detection_index": ("detection_index", "det_index", "detection_idx", "det_idx", "index"),
    "track_id": ("track_id", "track", "trackid", "id"),
}

# Written after the shared columns, so a reader of the shared set sees them first.
EXTRA_COLUMNS: dict[str, pa.DataType] = {
    "node": pa.string(),
    "day": pa.string(),
    "track_id": pa.string(),
    "tx_callsign": pa.string(),
    "fc_hz": pa.float64(),
    "config_version": pa.string(),
    "aircraft_type": pa.string(),
    "aircraft_class": pa.string(),
    "majority_hex": pa.string(),
    "label_share": pa.float64(),
    # Why a row has no class: "no_tag" (no detection on the track carried a hex),
    # "low_share" (a hex, but under --min-hex-share of the track's detections),
    # "class_unmapped" (a hex and a type, but neither the type code nor
    # aircraft_class names a class); null when labelled.
    "label_reason": pa.string(),
    "label_alt_m": pa.float64(),
    "n_detections": pa.int64(),
    "duration_s": pa.float64(),
    "doppler_mean_hz": pa.float64(),
    "doppler_std_hz": pa.float64(),
    "doppler_min_hz": pa.float64(),
    "doppler_max_hz": pa.float64(),
    "doppler_rate_hz_s": pa.float64(),
    "delay_rate_us_s": pa.float64(),
    "rr_consistency_ms": pa.float64(),
    "rr_consistency_flipped_ms": pa.float64(),
    "snr_mean_db": pa.float64(),
    "snr_max_db": pa.float64(),
    "snr_std_db": pa.float64(),
    # Added for the learned classifier (scripts/train_classifier.py).  SNR alone
    # is confounded by range, so the model reads it beside the delay; Doppler as
    # velocity (lambda * f / 2) lets one model span nodes with different carriers.
    # Files converted before these existed read as missing there.
    "delay_mean_us": pa.float64(),
    "delay_min_us": pa.float64(),
    "vel_mean_ms": pa.float64(),
    "vel_std_ms": pa.float64(),
    "vel_min_ms": pa.float64(),
    "vel_max_ms": pa.float64(),
    "abs_doppler_mean_hz": pa.float64(),
}
OUTPUT_COLUMNS = {**cols.ARCHIVE_COLUMNS, **EXTRA_COLUMNS}


def map_airframe(aircraft_type: str | None, aircraft_class: str | None) -> str | None:
    """Our class for an export row's ICAO type and coarse class: the type code first, then the class."""
    by_type = target_identity.class_from_type_code(aircraft_type)
    if by_type:
        return by_type
    return CLASS_FALLBACK.get((aircraft_class or "").strip().lower())


def _encode(arr) -> tuple[np.ndarray, list]:
    """``(codes, values)`` for a column: int32 codes into ``values``, -1 for null."""
    if isinstance(arr, pa.ChunkedArray):
        arr = pa.concat_arrays(arr.chunks) if arr.num_chunks else pa.array([], type=arr.type)
    enc = pc.dictionary_encode(arr)
    codes = pc.fill_null(enc.indices, -1).to_numpy(zero_copy_only=False).astype(np.int64)
    return codes, enc.dictionary.to_pylist()


def _floats(col) -> np.ndarray:
    return col.cast(pa.float64()).to_numpy(zero_copy_only=False).astype(np.float64)


def _num(x) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def _mode_per_group(group: np.ndarray, code: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Per group, its most common non-negative code and that code's count; ``(-1, 0)`` where it has none.

    Ties go to the lower code, so a result does not depend on row order.
    """
    best = np.full(n_groups, -1, dtype=np.int64)
    best_n = np.zeros(n_groups, dtype=np.int64)
    keep = code >= 0
    if not keep.any():
        return best, best_n
    width = int(code[keep].max()) + 1
    keys, counts = np.unique(group[keep] * width + code[keep], return_counts=True)
    g, c = keys // width, keys % width
    order = np.lexsort((-c, counts, g))
    last = np.r_[g[order][1:] != g[order][:-1], True]
    pick = order[last]
    best[g[pick]] = c[pick]
    best_n[g[pick]] = counts[pick]
    return best, best_n


def find_column(names, wanted: str, aliases) -> str | None:
    lower = {n.lower(): n for n in names}
    for alias in aliases:
        if alias in lower:
            return lower[alias]
    return None


def read_labels(path: Path) -> tuple[np.ndarray, np.ndarray, list]:
    """``(sorted join keys, track code per key, track ids)`` from a make_tracks labels file."""
    table = pq.read_table(path)
    found = {k: find_column(table.column_names, k, a) for k, a in LABEL_COLUMN_ALIASES.items()}
    missing = [k for k, v in found.items() if v is None]
    if missing:
        raise ValueError(f"{path}: no column for {missing}; it has {table.column_names}")
    key = _join_key(
        table.column(found["frame_ts_ms"]).to_numpy(zero_copy_only=False),
        table.column(found["detection_index"]).to_numpy(zero_copy_only=False),
    )
    codes, values = _encode(table.column(found["track_id"]))
    keys, first = np.unique(key, return_index=True)
    return keys, codes[first], values


def _join_key(frame_ts_ms, detection_index) -> np.ndarray:
    # 2**20 detections per frame is far past anything a node reports; the shifted
    # epoch-ms (about 1.8e12) still fits an int64 with room to spare.
    return frame_ts_ms.astype(np.int64) << 20 | detection_index.astype(np.int64)


def _unify(*encoded: tuple[np.ndarray, list]) -> tuple[list[np.ndarray], list]:
    """Re-code several columns into one shared value list, so equal strings compare equal."""
    values: list = []
    index: dict = {}
    out = []
    for codes, vals in encoded:
        remap = np.empty(len(vals) + 1, dtype=np.int64)
        remap[-1] = -1
        for i, v in enumerate(vals):
            if v not in index:
                index[v] = len(values)
                values.append(v)
            remap[i] = index[v]
        out.append(remap[codes])
    return out, values


class _Detections:
    """One node-day's detections as numpy arrays, in frame order."""

    def __init__(self, path: Path):
        names = pq.read_schema(path).names
        absent = [c for c in REQUIRED_DETECTION_COLUMNS if c not in names]
        if absent:
            raise ValueError(f"{path}: missing required columns {absent}")
        present = [c for c in (*REQUIRED_DETECTION_COLUMNS, *OPTIONAL_DETECTION_COLUMNS) if c in names]
        table = pq.read_table(path, columns=present)
        ts = table.column("frame_ts_ms").to_numpy(zero_copy_only=False)
        if len(ts) > 1 and (ts[1:] < ts[:-1]).any():
            table = table.take(pa.array(np.argsort(ts, kind="stable")))
        self.n = table.num_rows
        self.ts_ms = table.column("frame_ts_ms").to_numpy(zero_copy_only=False).astype(np.int64)
        self.index = table.column("detection_index").to_numpy(zero_copy_only=False).astype(np.int64)
        self.delay = _floats(table.column("delay_us"))
        self.doppler = _floats(table.column("doppler_hz"))
        self.snr = _floats(table.column("snr_db"))
        blank = np.full(self.n, np.nan)
        self.alt_ft = _floats(table.column("adsb_alt_baro")) if "adsb_alt_baro" in names else blank
        self.fc_hz = _floats(table.column("fc_hz")) if "fc_hz" in names else blank
        cpi = _floats(table.column("cpi_s")) if "cpi_s" in names else blank
        self.cpi_s = float(np.nanmedian(cpi)) if np.isfinite(cpi).any() else None
        self._table = table

    def strings(self, name: str) -> tuple[np.ndarray, list]:
        if name not in self._table.column_names:
            return np.full(self.n, -1, dtype=np.int64), []
        return _encode(self._table.column(name).cast(pa.string()))


def _windows(trk: np.ndarray, t: np.ndarray, window_s: float):
    """Row ranges of each ``window_s`` window, counted from its track's first frame."""
    new_track = np.r_[True, trk[1:] != trk[:-1]]
    track_start = np.flatnonzero(new_track)
    track_len = np.diff(np.r_[track_start, len(trk)])
    t0 = np.repeat(t[track_start], track_len)
    win = np.floor((t - t0) / window_s).astype(np.int64)
    new_win = new_track | np.r_[True, win[1:] != win[:-1]]
    starts = np.flatnonzero(new_win)
    return starts, np.r_[starts[1:], len(trk)], t0[starts] + win[starts] * window_s


def _comb_observations(det: _Detections, frame_start, frame_end, frame_id, tcode, body_rows, bin_hz):
    """One CombObs per body row: the lines at its delay among detections no other track holds."""
    obs = [NO_COMB] * len(body_rows)
    fs = frame_start[frame_id[body_rows]]
    sizes = frame_end[frame_id[body_rows]] - fs
    cum = np.cumsum(sizes)
    lo = 0
    nb = len(body_rows)
    while lo < nb:
        done = cum[lo - 1] if lo else 0
        hi = max(int(np.searchsorted(cum, done + _PAIR_BLOCK, side="right")), lo + 1)
        sz = sizes[lo:hi]
        body = np.repeat(np.arange(lo, hi), sz)
        within = np.arange(int(sz.sum())) - np.repeat(np.cumsum(sz) - sz, sz)
        pair = np.repeat(fs[lo:hi], sz) + within
        body_row = body_rows[body]
        keep = (np.abs(det.delay[pair] - det.delay[body_row]) <= COMB_DELAY_TOL_US) & (
            (tcode[pair] < 0) | (pair == body_row)
        )
        kept, kept_body = pair[keep], body[keep] - lo
        n_kept = np.bincount(kept_body, minlength=hi - lo)
        offset = np.cumsum(n_kept) - n_kept
        for k in np.flatnonzero(n_kept >= 2):
            rows = kept[offset[k] : offset[k] + n_kept[k]]
            b = body_rows[lo + k]
            obs[lo + k] = frame_comb(
                det.delay[rows], det.doppler[rows], det.snr[rows], det.delay[b], det.doppler[b], bin_hz=bin_hz
            )
        lo = hi
    return obs


def _track_labels(trk, eh, from_adsb, type_code, class_code, src_code, src_values, ntrk, min_share):
    """Per track: (hex code, share, label type code, label class code, source) under the majority rule."""
    n_rows = np.bincount(trk, minlength=ntrk)
    hex_code, hex_n = _mode_per_group(trk, eh, ntrk)
    share = np.where(n_rows > 0, hex_n / np.maximum(n_rows, 1), 0.0)
    labelled = (hex_code >= 0) & (share >= min_share)
    major = labelled[trk] & (eh == hex_code[trk])
    type_best, _ = _mode_per_group(trk, np.where(major, type_code, -1), ntrk)
    class_best, _ = _mode_per_group(trk, np.where(major, class_code, -1), ntrk)
    claim_values = {i for i, v in enumerate(src_values) if v == "claim"}
    hex_values = {i for i, v in enumerate(src_values) if v == "adsb_hex_lookup"}
    said_claim = np.isin(src_code, list(claim_values)) if claim_values else np.zeros(len(trk), bool)
    said_hex = np.isin(src_code, list(hex_values)) if hex_values else np.zeros(len(trk), bool)
    # A row that does not say where its type came from takes the source of the hex it was grouped by.
    is_claim = np.where(said_claim | said_hex, said_claim, ~from_adsb)
    claim_votes = np.bincount(trk[major], weights=is_claim[major], minlength=ntrk)
    major_n = np.bincount(trk[major], minlength=ntrk)
    source = np.where(major_n > 0, claim_votes / np.maximum(major_n, 1) > 0.5, False)
    return hex_code, share, labelled, type_best, class_best, source


def convert_node_day(
    node: str,
    day: str,
    detections_path: Path,
    labels_path: Path,
    window_s: float = DEFAULT_WINDOW_S,
    min_hex_share: float = DEFAULT_MIN_HEX_SHARE,
) -> tuple[list[dict], int]:
    """The windowed rows for one node-day, and how many detections it read."""
    det = _Detections(detections_path)
    keys, lab_code, track_ids = read_labels(labels_path)
    det_key = _join_key(det.ts_ms, det.index)
    pos = np.minimum(np.searchsorted(keys, det_key), max(len(keys) - 1, 0))
    hit = (keys[pos] == det_key) if len(keys) else np.zeros(det.n, bool)
    tcode = np.where(hit, lab_code[pos], -1) if len(keys) else np.full(det.n, -1, dtype=np.int64)

    new_frame = np.r_[True, det.ts_ms[1:] != det.ts_ms[:-1]] if det.n else np.zeros(0, bool)
    frame_start = np.flatnonzero(new_frame)
    frame_end = np.r_[frame_start[1:], det.n]
    frame_id = np.cumsum(new_frame) - 1

    finite = np.isfinite(det.delay) & np.isfinite(det.doppler) & np.isfinite(det.snr)
    rows_t = np.flatnonzero((tcode >= 0) & finite)
    if not rows_t.size:
        return [], det.n
    # Stable: detections are in frame order, so each track's rows stay in time order.
    body_rows = rows_t[np.argsort(tcode[rows_t], kind="stable")]
    trk_global = tcode[body_rows]
    present, trk = np.unique(trk_global, return_inverse=True)
    ntrk = len(present)
    t = det.ts_ms[body_rows] / 1000.0

    adsb_c, adsb_v = det.strings("adsb_hex")
    claim_c, claim_v = det.strings("claim_hex")
    (adsb_u, claim_u), hex_values = _unify((adsb_c, adsb_v), (claim_c, claim_v))
    from_adsb = adsb_u >= 0
    eh = np.where(from_adsb, adsb_u, claim_u)
    type_c, type_v = det.strings("aircraft_type")
    class_c, class_v = det.strings("aircraft_class")
    src_c, src_v = det.strings("aircraft_type_source")
    hex_code, share, labelled, type_best, class_best, claim_source = _track_labels(
        trk,
        eh[body_rows],
        from_adsb[body_rows],
        type_c[body_rows],
        class_c[body_rows],
        src_c[body_rows],
        src_v,
        ntrk,
        min_hex_share,
    )

    starts, ends, w_start_t = _windows(trk, t, window_s)
    nw = len(starts)
    wlen = ends - starts
    wid = np.repeat(np.arange(nw), wlen)
    f, d, snr = det.doppler[body_rows], det.delay[body_rows], det.snr[body_rows]
    fc = det.fc_hz[body_rows]

    def seg_sum(x):
        return np.add.reduceat(x, starts)

    tc = t - np.repeat(seg_sum(t) / wlen, wlen)
    stt = seg_sum(tc * tc)

    def slope(y):
        dev = y - np.repeat(seg_sum(y) / wlen, wlen)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(stt > 0, seg_sum(tc * dev) / stt, np.nan)

    f_mean = seg_sum(f) / wlen
    snr_mean = seg_sum(snr) / wlen
    f_std = np.sqrt(seg_sum((f - np.repeat(f_mean, wlen)) ** 2) / wlen)
    snr_std = np.sqrt(seg_sum((snr - np.repeat(snr_mean, wlen)) ** 2) / wlen)
    f_min, f_max = np.minimum.reduceat(f, starts), np.maximum.reduceat(f, starts)
    snr_max = np.maximum.reduceat(snr, starts)
    f_rate, d_rate = slope(f), slope(d)
    abs_f_max = np.maximum.reduceat(np.abs(f), starts)
    abs_f_mean = seg_sum(np.abs(f)) / wlen
    d_mean = seg_sum(d) / wlen
    d_min = np.minimum.reduceat(d, starts)
    # A bistatic Doppler is f = -(d range/dt) / lambda, and the speed floor above
    # already takes lambda * f / 2 as a velocity, so these use the same scale.
    # A window with no carrier reads NaN, which _num turns into a null.
    with np.errstate(invalid="ignore", divide="ignore"):
        half_lambda = C_M_S / fc[starts] / 2.0

    # Range-rate consistency.  The bistatic range grows with delay, so
    # d(range)/dt = c * d(delay)/dt.  retina_simulation.world._bistatic_doppler
    # gives doppler = (fc/c) * (v . u_tx + v . u_rx) with each u pointing from the
    # target to the site, so a target closing on the sites reads positive Doppler
    # while its range shrinks: d(range)/dt = -lambda * doppler.  That is the sign
    # convention checked here.  The simulator was built to match blah2, but the
    # real nodes' sign is not independently verified, so the opposite convention's
    # residual is written beside it: if it is consistently the smaller one on real
    # data, the convention above is wrong for the export and the two columns swap.
    chunk_key = wid * 100_000 + np.floor((t - np.repeat(w_start_t, wlen)) / _RR_CHUNK_S).astype(np.int64)
    c_starts = np.flatnonzero(np.r_[True, chunk_key[1:] != chunk_key[:-1]])
    c_len = np.diff(np.r_[c_starts, len(t)])
    c_wid = wid[c_starts]
    c_t = np.add.reduceat(t, c_starts) / c_len
    c_tc = t - np.repeat(c_t, c_len)
    c_stt = np.add.reduceat(c_tc * c_tc, c_starts)
    c_dev = d - np.repeat(np.add.reduceat(d, c_starts) / c_len, c_len)
    with np.errstate(invalid="ignore", divide="ignore"):
        c_rr_delay = np.where(c_stt > 0, np.add.reduceat(c_tc * c_dev, c_starts) / c_stt, np.nan) * 1e-6 * C_M_S
        c_rr_doppler = (C_M_S / fc[c_starts]) * np.add.reduceat(f, c_starts) / c_len
    c_ok = (c_len >= _RR_MIN_DETECTIONS) & np.isfinite(c_rr_delay) & np.isfinite(c_rr_doppler)
    resid = np.where(c_ok, np.abs(c_rr_delay + c_rr_doppler), np.nan)
    resid_flipped = np.where(c_ok, np.abs(c_rr_delay - c_rr_doppler), np.nan)
    c_bounds = np.searchsorted(c_wid, np.arange(nw + 1))

    bin_hz = 1.0 / det.cpi_s if det.cpi_s else _DEFAULT_BIN_HZ
    comb = _comb_observations(det, frame_start, frame_end, frame_id, tcode, body_rows, bin_hz)

    tx_c, tx_v = det.strings("tx_callsign")
    cv_c, cv_v = det.strings("config_version")
    alt_m = det.alt_ft[body_rows] * FT_TO_M
    eh_body = eh[body_rows]
    body_snr = snr

    airframe_of_track = {}
    for k in range(ntrk):
        if labelled[k]:
            airframe_of_track[k] = map_airframe(
                type_v[type_best[k]] if type_best[k] >= 0 else None,
                class_v[class_best[k]] if class_best[k] >= 0 else None,
            )

    def median_of(values):
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else None

    out = []
    for w in range(nw):
        s, e = int(starts[w]), int(ends[w])
        k = int(trk[s])
        track_id = str(track_ids[present[k]])
        is_labelled = bool(labelled[k])
        hex_label = hex_values[hex_code[k]] if hex_code[k] >= 0 else None
        floor = motion_classifier.doppler_speed_floor_ms(float(abs_f_max[w]), _num(fc[s]))
        motion = motion_classifier.classify(None, speed_floor_ms=floor)
        acc = CombAccumulator()
        for j in range(s, e):
            acc.add(comb[j], body_snr[j])
        summary = acc.summary()
        label_alt = None
        if is_labelled:
            tagged = (eh_body[s:e] == hex_code[k]) & np.isfinite(alt_m[s:e])
            label_alt = median_of(alt_m[s:e][tagged])
        r = c_bounds[w], c_bounds[w + 1]
        row = {
            cols.GROUP_COLUMN: hex_label if is_labelled else f"{node}:{day}:{track_id}",
            "window_start_s": float(w_start_t[w]),
            "world": "real",
            "node_ids": node,
            "n_nodes": 1,
            "position_source": POSITION_SOURCE,
            cols.LABEL_COLUMN: airframe_of_track.get(k),
            "label_source": ("claim" if claim_source[k] else "hex") if is_labelled else None,
            "type_code": type_v[type_best[k]] if is_labelled and type_best[k] >= 0 else None,
            **cols.motion_row(motion),
            **cols.comb_row(summary),
            "median_alt_m": None,
            "median_body_snr_db": summary["median_body_snr_db"],
            "n_frames": e - s,
            "node": node,
            "day": day,
            "track_id": track_id,
            "tx_callsign": tx_v[tx_c[body_rows[s]]] if tx_c[body_rows[s]] >= 0 else None,
            "fc_hz": _num(fc[s]),
            "config_version": cv_v[cv_c[body_rows[s]]] if cv_c[body_rows[s]] >= 0 else None,
            "aircraft_type": type_v[type_best[k]] if is_labelled and type_best[k] >= 0 else None,
            "aircraft_class": class_v[class_best[k]] if is_labelled and class_best[k] >= 0 else None,
            "majority_hex": hex_label,
            "label_share": float(share[k]),
            "label_reason": _label_reason(hex_code[k] >= 0, is_labelled, airframe_of_track.get(k)),
            "label_alt_m": label_alt,
            "n_detections": e - s,
            "duration_s": float(t[e - 1] - t[s]),
            "doppler_mean_hz": float(f_mean[w]),
            "doppler_std_hz": float(f_std[w]),
            "doppler_min_hz": float(f_min[w]),
            "doppler_max_hz": float(f_max[w]),
            "doppler_rate_hz_s": _num(f_rate[w]),
            "delay_rate_us_s": _num(d_rate[w]),
            "rr_consistency_ms": median_of(resid[r[0] : r[1]]),
            "rr_consistency_flipped_ms": median_of(resid_flipped[r[0] : r[1]]),
            "snr_mean_db": float(snr_mean[w]),
            "snr_max_db": float(snr_max[w]),
            "snr_std_db": float(snr_std[w]),
            "delay_mean_us": float(d_mean[w]),
            "delay_min_us": float(d_min[w]),
            "vel_mean_ms": _num(half_lambda[w] * f_mean[w]),
            "vel_std_ms": _num(half_lambda[w] * f_std[w]),
            "vel_min_ms": _num(half_lambda[w] * f_min[w]),
            "vel_max_ms": _num(half_lambda[w] * f_max[w]),
            "abs_doppler_mean_hz": float(abs_f_mean[w]),
        }
        out.append(row)
    return out, det.n


def _label_reason(has_hex: bool, is_labelled: bool, airframe: str | None) -> str | None:
    if not has_hex:
        return "no_tag"
    if not is_labelled:
        return "low_share"
    return None if airframe in TARGET_CLASSES else "class_unmapped"


def write_rows(rows: list[dict], path: Path) -> None:
    """Write atomically, so an interrupted run never leaves a half file that resume would trust."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    cols.write_parquet(rows, tmp, OUTPUT_COLUMNS)
    os.replace(tmp, path)


def run_job(job: dict) -> dict:
    t0 = time.perf_counter()
    rows, n_in = convert_node_day(
        job["node"], job["day"], job["detections"], job["labels"], job["window_s"], job["min_hex_share"]
    )
    write_rows(rows, job["out"])
    per_class = Counter(r[cols.LABEL_COLUMN] for r in rows if r[cols.LABEL_COLUMN] in TARGET_CLASSES)
    reasons = Counter(r["label_reason"] for r in rows if r["label_reason"])
    unmapped = Counter(
        f"{r['aircraft_class'] or '-'} / {r['aircraft_type'] or '-'}"
        for r in rows
        if r["label_reason"] == "class_unmapped"
    )
    return {
        "reasons": dict(reasons),
        "unmapped": dict(unmapped),
        "node": job["node"],
        "day": job["day"],
        "detections": n_in,
        "rows": len(rows),
        "labelled": sum(per_class.values()),
        "per_class": dict(per_class),
        "seconds": time.perf_counter() - t0,
    }


def _split(text: str | list[str] | None) -> list[str]:
    items = [text] if isinstance(text, str) else (text or [])
    return [p.strip() for item in items for p in item.split(",") if p.strip()]


def node_shares(nodes_csv: Path) -> dict[str, float]:
    """``tagged_share`` per node from nodes.csv, whose node column may be called node or node_id."""
    with open(nodes_csv, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        names = reader.fieldnames or []
        node_col = find_column(names, "node", ("node", "node_id", "id"))
        share_col = find_column(names, "tagged_share", ("tagged_share",))
        if node_col is None or share_col is None:
            raise ValueError(f"{nodes_csv}: needs a node column and tagged_share; it has {names}")
        return {row[node_col]: float(row[share_col]) for row in reader if row[share_col] not in ("", None)}


def plan(args) -> tuple[list[dict], list[str]]:
    """The node-days to convert, and a note for each node or day skipped."""
    export, tracks, out = Path(args.export_dir), Path(args.tracks_dir), Path(args.out)
    notes = []
    nodes = _split(args.nodes) or sorted(
        p.name.removeprefix("node=") for p in (export / "detections").glob("node=*") if p.is_dir()
    )
    excluded = set(_split(args.exclude_nodes))
    for n in [n for n in nodes if n in excluded]:
        notes.append(f"{n}: excluded")
    nodes = [n for n in nodes if n not in excluded]
    if args.min_tagged_share is not None:
        shares = node_shares(export / "nodes.csv")
        for n in [n for n in nodes if shares.get(n, 0.0) < args.min_tagged_share]:
            notes.append(f"{n}: tagged_share {shares.get(n)} below {args.min_tagged_share}")
        nodes = [n for n in nodes if shares.get(n, 0.0) >= args.min_tagged_share]
    jobs = []
    for node in nodes:
        for path in sorted((export / "detections" / f"node={node}").glob("*.parquet")):
            day = path.stem
            if (args.date_from and day < args.date_from) or (args.date_to and day > args.date_to):
                continue
            labels = tracks / f"node={node}" / "labels" / f"{day}.parquet"
            target = out / f"node={node}" / f"{day}.parquet"
            if not labels.is_file():
                notes.append(f"{node} {day}: no labels file, skipped (build tracks with make_tracks first)")
            elif target.exists() and not args.overwrite:
                notes.append(f"{node} {day}: already converted, skipped")
            else:
                jobs.append(
                    {
                        "node": node,
                        "day": day,
                        "detections": path,
                        "labels": labels,
                        "out": target,
                        "window_s": args.window_s,
                        "min_hex_share": args.min_hex_share,
                    }
                )
    return jobs, notes


def _date(text: str) -> str:
    return date.fromisoformat(text).isoformat()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", required=True, help="the export root: detections/ and nodes.csv")
    p.add_argument("--tracks-dir", required=True, help="root holding node=<node>/labels/<day>.parquet from make_tracks")
    p.add_argument("--out", required=True, help="output directory; writes node=<node>/<day>.parquet")
    p.add_argument("--nodes", nargs="*", help="nodes to convert (space or comma separated); default every node")
    p.add_argument("--from", dest="date_from", type=_date, help="first UTC day, YYYY-MM-DD")
    p.add_argument("--to", dest="date_to", type=_date, help="last UTC day, inclusive")
    p.add_argument(
        "--exclude-nodes",
        default=DEFAULT_EXCLUDED_NODES,
        help="comma separated; the default is the README's chance-tag nodes (WNJU, Crystal Palace)",
    )
    p.add_argument("--min-tagged-share", type=float, help="skip nodes whose nodes.csv tagged_share is below this")
    p.add_argument(
        "--min-hex-share",
        type=float,
        default=DEFAULT_MIN_HEX_SHARE,
        help="share of a track's detections carrying its majority hex needed to label it",
    )
    p.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S)
    p.add_argument("--overwrite", action="store_true", help="redo node-days that already have output")
    p.add_argument("--workers", type=int, default=1, help="processes, one node-day each")
    return p.parse_args(argv)


def summarise(results: list[dict]) -> None:
    rows = sum(r["rows"] for r in results)
    labelled = sum(r["labelled"] for r in results)
    detections = sum(r["detections"] for r in results)
    per_class = Counter()
    for r in results:
        per_class.update(r["per_class"])
    print(f"\nconverted {len(results)} node-days: {detections} detections -> {rows} rows")
    print(
        f"labelled with a class the baseline predicts: {labelled}/{rows} ({labelled / rows:.1%})" if rows else "no rows"
    )
    for c in TARGET_CLASSES:
        print(f"  {c:<11}{per_class.get(c, 0):>8}")
    print(f"  {'unlabelled':<11}{rows - labelled:>8}  (written anyway; the report ignores them)")
    reasons, unmapped = Counter(), Counter()
    for r in results:
        reasons.update(r.get("reasons", {}))
        unmapped.update(r.get("unmapped", {}))
    if reasons:
        print("why unlabelled (rows):")
        for why, meaning in (
            ("no_tag", "no ADS-B tag on any detection: clutter, or an untagged aircraft"),
            ("low_share", "tagged, but the majority hex is under the share threshold"),
            ("class_unmapped", "a known aircraft whose type maps to no class"),
        ):
            print(f"  {why:<15}{reasons.get(why, 0):>8}  {meaning}")
    if unmapped:
        print("unmapped aircraft (aircraft_class / type), most common:")
        for name, n in unmapped.most_common(15):
            print(f"  {n:>8}  {name}")


def main(argv=None) -> int:
    args = parse_args(argv)
    jobs, notes = plan(args)
    for line in notes:
        print(f"note: {line}")
    from services import aircraft_db

    if not aircraft_db.available():
        print("note: no aircraft registry (AIRCRAFT_DB_PATH): the type code maps from the built-in tables only")
    print(f"{len(jobs)} node-days to convert")
    results = []

    def done(r):
        results.append(r)
        rate = r["detections"] / r["seconds"] if r["seconds"] else 0.0
        print(
            f"[{len(results)}/{len(jobs)}] {r['node']} {r['day']}: {r['detections']} detections -> {r['rows']} rows, "
            f"{r['labelled']} labelled, {r['seconds']:.1f}s ({rate:,.0f} det/s)",
            flush=True,
        )

    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for r in pool.map(run_job, jobs):
                done(r)
    else:
        for job in jobs:
            done(run_job(job))
    if results:
        summarise(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
