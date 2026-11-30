# Target classification

Every entry in the aircraft feed carries up to two independent answers to
"what is this?". The first is the **label** from the target's ICAO hex. The
second is the **motion baseline**, read from how the target moves. Both use one
vocabulary:

| Class | What it covers | Vancouver examples |
| --- | --- | --- |
| `jet` | Turbofan and turbojet fixed wing, any size | YVR airliners (737, A320, 777), bizjets |
| `turboprop` | Turbine-driven propeller fixed wing | Dash 8 and Saab 340 regionals, King Air, turbine Otters and Caravans |
| `piston` | Piston and electric prop-driven fixed wing, ultralights | Boundary Bay and Pitt Meadows trainers (C172, PA-28), Beaver floatplanes, Harbour Air's electric Beaver |
| `helicopter` | Any rotary wing | Helijet, air ambulance, police |
| `drone` | UAVs | Small multirotors and fixed-wing UAVs |
| `other` | Gliders, balloons and airships, gyrocopters, tiltrotors, ground vehicles, towers. Label only: the baseline never predicts it and the scorecard does not record it | Gliders, balloons, airport vehicles |

The classes are bins of what produces the Doppler signature, not of airframe
shape. The end goal is Doppler and micro-Doppler classification, so the labels
follow the source of the return: a jet's compressor and turbine blades, a
propeller's blades, a rotor's blades, or only a small body. A Dash 8 and an
A320 look alike to a motion model at cruise, but their micro-Doppler differs,
which is why they are different classes. Jet and turboprop motion envelopes
overlap on purpose. Separating them is expected to need Doppler, and the
scorecard is meant to show it.

## 1. The label: hex lookup

`services/target_identity.py`, backed by `services/aircraft_db.py`.

- **Aircraft registry.** This is the tar1090-db export of Mictronics' readsb
  database, the same data tar1090 labels aircraft with. It has ~620k rows of
  hex, registration, type designator, flags, description and operator. A type
  table maps each designator to its ICAO class (`L2J`, `H1T`...) and wake
  category. `class_from_icao` reduces that to a class above.
- **ADS-B emitter category** (`A7`, `B1`–`B7`, `C1`–`C3`). This is the
  fallback for hexes the registry doesn't have. `A7` is a helicopter, `B6` a
  drone, `B4` (ultralight) piston, and `B1`–`B3`, `B7` and `C1`–`C3` other.
  `A1`–`A6` are deliberately unmapped: they are weight classes, and a "small"
  or "large" aircraft can be a jet, a turboprop or a piston twin, so the
  category cannot make the one distinction the bins turn on. Nodes don't send it today. The
  adsb.lol cache does, and any ADS-B record that carries `category` is read.

The registry is converted once into a SQLite file,
`backend/data/aircraft_db.sqlite` (or `AIRCRAFT_DB_PATH`). Each lookup is one
indexed read behind an LRU cache, so 620k rows never sit in the server's
memory. The file comes from one of two places:

- the `aircraft_db_refresh` task, where `AIRCRAFT_DB_ENABLED=1`, which builds
  it at boot and rebuilds it weekly. Staging sets the flag. Production doesn't
  yet.
- `python scripts/fetch_aircraft_db.py`, by hand, anywhere.

With no file, nothing is labelled and the feed is unchanged. A file that is
built or replaced while the server runs is picked up on the next lookup.

The feed entry gets `identity`:

```json
{"source": "aircraft_db", "class": "turboprop", "military": false,
 "registration": "C-FDHD", "type_code": "DH8D", "type_name": "DHC-8-400 Dash 8Q",
 "icao_class": "L2T", "wtc": "M", "operator": "Porter", "blades": 6}
```

The registry outranks any inference, so where the label has a class, the
legacy `target_class` (`aircraft` / `drone`) follows it.

### Blade counts

`BLADES` in `target_identity.py` maps a type designator to its propeller or
main-rotor blade count, and the identity carries `blades` when the type is in
it. Blade count sets the spacing of the micro-Doppler lines (blade-passing
frequency is blades times rotation rate), so it is the one airframe fact a
Doppler classifier wants beyond the class. The values are for the common
variant of each type, from general knowledge, and should be verified.

| Type | Blades | Type | Blades | Type | Blades |
| --- | --- | --- | --- | --- | --- |
| DH8D | 6 | DH8A / DH8B / DH8C | 4 | AT72 / AT76 / AT45 / AT75 | 6 |
| SF34 | 4 | DHC6 | 3 | C172 / C152 / PA28 | 2 |
| R44 / R22 | 2 | AS50 | 3 | EC35 / S76 / B412 | 4 |
| B06 | 2 | EC30 | 3 | A139 | 5 |

Three cases are never looked up:

- synthetic-fleet hexes, which are random and would match some real
  aircraft;
- non-ICAO `~` addresses;
- solver-minted `mn…`/`pr…` hexes.

## 2. The motion baseline

`services/motion_classifier.py`. It uses no identity, no signature and no
learned weights.

Features come from the target's trail in `state.track_histories`:

- median speed and 90th-percentile speed;
- altitude;
- median turn rate and median climb rate;
- the fraction of time spent hovering.

Every rate is taken over chords at least 10 s long. A multinode solve is only
good to a few hundred metres, so differencing consecutive 1 Hz points would
measure the noise.

Each class has a trapezoidal envelope per feature. The flat top is how the
class typically flies; the tapers show how far it can stretch. A class scores
its prior × the product of its memberships. A class that cannot hover (jet, turboprop, piston) is
penalised. The scores are normalised into a distribution.

A feature the target didn't yield is left out rather than guessed. The verdict
is `unknown` unless the best class reaches 0.35 and beats its own prior by 25%.
Without that rule the prior alone would answer for a target that has shown
nothing.

Only `multinode_solve` and `adsb_single_node` positions are measured
positions, so only their trails are read as motion. A single-node arc's drawn
point is the arc midpoint, so its trail records the delay changing, not the
target moving. Those entries use their **Doppler floor** instead: bistatic
range rate is at most twice the target's speed, so `|v| ≥ λ·|f_d| / 2`. At
195 MHz, −150 Hz means at least 115 m/s, which rules out every slow class.

The feed entry gets `motion_class`:

```json
{"class": "jet", "confidence": 0.98,
 "scores": {"jet": 0.98, "...": 0.0},
 "features": {"span_s": 60.0, "n_chords": 6, "speed_ms": 231.2, "alt_m": 11000.0}}
```

The baseline does not set `target_class`. It is published beside it until the
scorecard shows it has earned that.

## 3. Scoring the baseline

Wherever a target has both a labelled class and a motion verdict, the pair is
a labelled example. `GET /api/admin/classification/scorecard` reports, over the
last 6 h with one vote per transponder (its latest pair):

- **accuracy**: over the targets the baseline committed on;
- **coverage**: how many targets it committed on at all;
- per-class recall and precision;
- the full confusion matrix, `unknown` included;
- `by_altitude`: the same confusion matrix, with targets, decided and
  accuracy, for each band of the target's altitude (`<1km`, `1-3km`,
  `3-6km`, `>6km`, `unknown`). It shows whether motion separates a jet from a
  turboprop only at cruise;
- whether the registry is loaded, and how old it is.

That number is the one a learned classifier has to beat.

## 4. Real data: from a node's detections to a dataset

Nothing here needs a code change once a node streams detections. The flow:

1. **Node frames** arrive with parallel `delay`, `doppler` and `snr` arrays and
   go through `PassiveRadarPipeline.process_frame`, like simulated ones.
2. **Tracker:** builds tracks per node; multinode solves where nodes overlap.
3. **Comb features:** after each frame, every track whose newest detection came
   from that frame is checked for extra detections at its delay
   (`services/comb_features.py`). The tracker's own association picks the body
   line. Detections it gave other tracks are excluded. The summary rides on the
   feed entry as `comb`.
4. **Motion classifier + hex label:** `classify_feed` annotates every feed
   entry with `motion_class` and, where a transponder names it, `identity`.
5. **Archive:** `services/classification_archive.py` folds each target into
   60 s windows and writes them hourly to Parquet at
   `backend/data/classification_archive/YYYY/MM/DD/HH.parquet`. That is the
   `backend-data` volume, `/app/backend/data` inside the container.
6. **Report / export:** `scripts/classification_report.py` prints the
   scorecard, comb tables and jet-vs-turboprop table, and `--export` writes a
   training set with a `group` column (the hex) for splitting by aircraft.

Environment:

| Variable | Default | Effect |
| --- | --- | --- |
| `AIRCRAFT_DB_ENABLED` | off (on in staging and production compose) | Downloads the registry. Without it real traffic gets no hex label |
| `CLASSIFICATION_ARCHIVE_ENABLED` | on unless exactly `0` | Writes the archive |

Running the report on the server:

```bash
docker compose exec backend python scripts/classification_report.py \
  data/classification_archive --world real --label-source hex \
  --export data/classification-real.parquet
```

`GET /api/admin/classification/scorecard` also shows the archive's buffered
and written row counts and its last flush.

What a node needs before its data is useful:

- **ADS-B enabled.** Detections carry a hex only when the node's ADS-B truth
  source is on. Without it the node's targets are classified but unlabelled.
- **A Doppler window of about ±1000 Hz** at ~500 MHz. At that carrier an
  airliner's Doppler and a rotor's comb both reach several hundred Hz, and a
  ±300 Hz window clips them.
- **Overlap with other nodes,** for multinode tracks. A lone node mostly
  yields the single-node Doppler speed floor, which is why the baseline answers
  `unknown` for most windows.

Known issue: in simulation, rotor comb lines produce spurious confirmed tracks.
See `docs/design-notes/2026-11-17-comb-lines-vs-tracker.md`.

## 5. Using the Offworld detection export

Offworld Labs publishes an export of every real node's detections, one Parquet
file per node per UTC day. It is the largest source of real, ADS-B-labelled
Doppler data there is, and `backend/scripts/convert_detection_export.py` turns
it into the same windowed rows as section 4's archive, so
`scripts/classification_report.py` scores it unchanged. Read the export's own
README first: it documents the columns and the nodes to distrust.

The flow:

1. **Download** the days and nodes you want, following the export's README.
   Nothing here fetches it for you, and no credential belongs in this repo, a
   command line you share, or a commit.
2. **Rebuild tracks** for those node-days with the export's
   `tools/make_tracks.py`. The export carries detections only; the converter
   needs `labels/<day>.parquet` (which detection is on which track) from it.
3. **Convert:** `convert_detection_export.py` joins the two, labels each track
   from the aircraft its detections name, cuts it into 60 s windows and writes
   the motion baseline, radar-only track features and comb features per window.
4. **Report:** run `classification_report.py` on the output.

The converter needs only `numpy` and `pyarrow`, and this repo's `backend/` on the
path. `make_tracks.py` needs `retina-tracker` as well. Use two environments if
you like; one is fine.

The tracker is pinned to the commit this server ran during the export
period (`libs/retina-tracker`). Newer retina-tracker passes `stitch_id` to the
event writer, and the export's `make_tracks.py` fails on it with
`TypeError: Collector.write_event() got an unexpected keyword argument 'stitch_id'`.

### Windows PowerShell

One-time setup, from a checkout of this repo:

```powershell
cd retina-server\backend
python -m venv .venv-export
.\.venv-export\Scripts\Activate.ps1
pip install numpy pyarrow "retina-tracker @ git+https://github.com/offworldlabs/retina-tracker@2d31f007dc14aebc420395641ce3d192daba5293"
```

Start small. Rebuild one node for one week (see the cost note below), convert
it, and score it:

```powershell
python <export>\tools\make_tracks.py --node-dir <export>\detections\node=ndec81bwl2c37z2 `
  --out <tracks>\node=ndec81bwl2c37z2 --from 2026-11-01 --to 2026-11-07

python scripts\convert_detection_export.py --export-dir <export> --tracks-dir <tracks> `
  --out <dataset> --nodes ndec81bwl2c37z2 --from 2026-11-01 --to 2026-11-07 --workers 4

python scripts\classification_report.py <dataset>
```

`<export>`, `<tracks>` and `<dataset>` are folders on your disk. Run the
converter from the `backend` folder, as above: it finds its modules relative to
itself, but the report and the converter share `services\`.

### bash

```bash
cd retina-server/backend
python -m venv .venv-export && source .venv-export/bin/activate
pip install numpy pyarrow "retina-tracker @ git+https://github.com/offworldlabs/retina-tracker@2d31f007dc14aebc420395641ce3d192daba5293"

python <export>/tools/make_tracks.py --node-dir <export>/detections/node=ndec81bwl2c37z2 \
  --out <tracks>/node=ndec81bwl2c37z2 --from 2026-11-01 --to 2026-11-07

python scripts/convert_detection_export.py --export-dir <export> --tracks-dir <tracks> \
  --out <dataset> --nodes ndec81bwl2c37z2 --from 2026-11-01 --to 2026-11-07 --workers 4

python scripts/classification_report.py <dataset>
```

The converter skips a node-day that already has output, so an interrupted run
resumes; `--overwrite` redoes them. A node-day with no labels file is skipped
and reported, and nothing is written for it, so building its tracks later and
re-running picks it up. `--min-hex-share` (default 0.6), `--window-s` (60),
`--min-tagged-share` and `--exclude-nodes` are in `--help`.

### Which nodes first

Start with busy nodes whose tags are mostly right: the ones with a high
`tagged_share` in the export's `nodes.csv` and a local receiver. The Atlanta
pair, `ndec81bwl2c37z2` and `ndex3way5f0mpgw`, is the place to begin. Their
delays carry a +0.4 / +0.6 µs offset, which shifts delay but not Doppler, so
the Doppler-only features here are unaffected. Pick the rest from `nodes.csv`
with `--min-tagged-share`, rather than converting all 23.

### What the rows are, and what to distrust

- **Chance-tag nodes.** The ADS-B tag is loose (an aircraft predicted within
  about 2 km and 5 Hz of a detection), and on some nodes it is mostly chance.
  `ndej2abgimt4t8q` (WNJU) and `nde8hru75mgf5l8` (Crystal Palace) are excluded
  by default. A track whose detections do not agree on one aircraft is also
  left unlabelled by `--min-hex-share`, but a node that tags the wrong aircraft
  consistently is not caught by it. Exclude it.
- **Single node, so the baseline gets a Doppler floor only.** `alt_m`, speed,
  turn rate and climb are null. The baseline mostly answers `unknown`, as it
  does on a lone live node; the reason to run the report is the confusion
  matrix by label source and the comb table, not the baseline's accuracy.
- **No ADS-B value is a feature.** `label_alt_m` (the tags' median altitude,
  in metres) is label-side only. The report bands targets by it when `alt_m` is
  null, which only decides which altitude row a verdict is counted in. Keep it
  out of any model's inputs.
- **Receiver positions are offset** by up to a few kilometres in the export, so
  nothing here uses them, and the transmitter position is not used either.
- **The label is the track's majority aircraft.** One aircraft per track: the
  hex most of its detections carry (the node's tag, else the server's claim),
  with `label_share` its share. A track that hands over between two aircraft
  takes the larger. `label_source` is `hex` when the type came from the
  registry lookup on the node's tag and `claim` when the server's association
  supplied it.
- **Classes come from the type code first.** The ICAO type (`aircraft_type`)
  is mapped through `services.target_identity` (the blade-count types, the
  override table, and the registry's type table when `AIRCRAFT_DB_PATH` names
  one). Only when it decides nothing does the export's `aircraft_class` apply:
  widebody, narrowbody and bizjet are jet, turboprop is turboprop, light_GA is
  piston, helicopter is helicopter. `regional` is left null, because it is a
  regional jet or a turboprop and only the type says which; so are
  military_transport and unknown. Without a registry file, many jets are still
  labelled by class, but a regional jet is not. Both raw fields are kept in
  the row.
- **Comb lines must stay off the tracks.** The comb features read every
  detection of the frame that no *other* track holds, so a tracker that gives a
  rotor's lines their own tracks (see the note at the end of section 4) removes
  the signal. Check `comb_frac_frames` on a known turboprop before trusting the
  table.

### Cost

Rebuilding tracks is the slow step, at about 1,000 detections per second per
core. The README puts the whole export at about 200 core-hours, so do not start
there: one busy node-week is a few core-hours. The converter itself is fast:
about 78,000 detections per second per core on a synthetic day (1.06 M
detections, a fifth of them on tracks, three turboprops with combs in every
frame), most of it in `frame_comb` on the bodies that have lines beside them.
Output rows are about one per 100 track detections, so the dataset is small.

### Training a classifier

`scripts/train_classifier.py` fits the first learned model on the converted
dataset: a histogram gradient-boosted tree (`HistGradientBoostingClassifier`,
which takes missing values natively) on radar-only features, with classes
weighted to balance. It needs `numpy`, `pyarrow` and `scikit-learn` and nothing
else. It reads the same `<dataset>` folder the report does, and runs the
motion baseline on the same rows so the two can be compared.

The converter now also writes the window's mean and minimum delay and the
Doppler as velocity (`vel_*_ms`, wavelength times Doppler over two, so a model
can span nodes with different carriers) and the mean absolute Doppler. **Files
converted before this lack them: re-run the converter with `--overwrite` to get
them.** Old files still load; the trainer reads the missing columns as NaN, so
the model runs but without those features.

Windows PowerShell, in the same `backend` folder:

```powershell
pip install numpy pyarrow scikit-learn

python scripts\convert_detection_export.py --export-dir <export> --tracks-dir <tracks> `
  --out <dataset> --nodes ndec81bwl2c37z2 --from 2026-11-01 --to 2026-11-07 --workers 4 --overwrite

python scripts\train_classifier.py <dataset> --out-dir <model_out>
python scripts\train_classifier.py <dataset> --out-dir <model_out> --save-model
```

bash:

```bash
pip install numpy pyarrow scikit-learn

python scripts/convert_detection_export.py --export-dir <export> --tracks-dir <tracks> \
  --out <dataset> --nodes ndec81bwl2c37z2 --from 2026-11-01 --to 2026-11-07 --workers 4 --overwrite

python scripts/train_classifier.py <dataset> --out-dir <model_out>
python scripts/train_classifier.py <dataset> --out-dir <model_out> --save-model
```

Useful options: `--max-rows-per-class 5000` for a quick run (it samples whole
aircraft, never single windows), `--nodes`, `--min-label-share` (0.6),
`--min-detections` (10), `--no-importance`, and `--holdout-node <node>`, which
trains on every other node and tests on that one, to see whether the model
carries across sites. Without it, the split is 5-fold `GroupKFold` by aircraft,
so no aircraft is in both train and test, and every window gets an out-of-fold
prediction. With `--out-dir` it writes `metrics.json`, `feature_importance.csv`
and `oof_predictions.parquet`; `--save-model` adds `model.joblib` fitted on all
rows, with `model_features.json` beside it.

**Which numbers to read.** Accuracy is not one of them. About 88% of the
labelled aircraft are jets, so a predictor that says "jet" every time is 88%
accurate and has learned nothing. The scorecard now prints, on each card's
summary line:

- `balanced_accuracy`: recall averaged over the classes that have targets, each
  class counting equally, and "unknown" counting as wrong. Always-jet scores
  0.25 with four classes present, however many jets there are.
- `macro_f1`: the same equal weighting, over precision and recall together.
- `majority=<class>@<share>`: the accuracy of always guessing the commonest
  class. A warning prints when accuracy is within 2 points of it.

The trainer prints each of these per window and per aircraft (the aircraft's
window probabilities averaged, then the largest taken; this is the number that
matters, since a window is not an independent sample), beside the motion
baseline's on the same rows, the per-class recall, and the top 15 features by
permutation importance (the drop in balanced accuracy when one is shuffled).

**Class imbalance.** The classes are not close to balanced (in one Atlanta
week: jets about 138k windows, piston 8.8k, turboprop 2.7k, helicopter 0.7k),
and a rare class has few aircraft as well as few windows: its recall comes from
a handful of aircraft, so it is noisy, and it moves a lot with the fold. Class
weighting stops the model ignoring the small classes at the price of more false
alarms from them; look at precision as well as recall. A model that scores well
only on the node it trained on has learned the site, so check `--holdout-node`
before believing it. The feature list is in one constant in the script and
contains nothing from the label side (ADS-B altitude, type, hex, node, day, the
baseline's verdict), and the script asserts that.
