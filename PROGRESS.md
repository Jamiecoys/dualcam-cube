# Progress

Machine: MacBook with Apple M2, macOS 27.2, Python 3.12.3, uv. Cameras: FaceTime HD Camera + iPhone via
Continuity Camera.

## Milestone 0: Setup and references ✅ (2026-12-01)

**Works**
- `uv` project with `pytest` and `ruff`; layout `dualcam/{capture,vision,cube,decode,analysis,ui}`, `tests/`.
- Refs cloned into `refs/` (gitignored): cubevision, RubixCube, Cube-Solve-Reconstruct-App.
- `dualcam fetch-models` downloads the v7 zip, checks its pinned sha256 and unpacks it into `data/models/`.
- `dualcam models [--device auto|cpu|coreml]` verifies every file's sha256 against its JSON, loads all four
  models, prints I/O shapes, checks them against the metadata, and times a dummy run.
- `docs/notes-from-refs.md`: model I/O spec and decoder design as found in the code.
- 11 tests pass.

**Numbers** (dummy input, batch 2)

| Model | CPU ms/img | CoreML ms/img |
|---|---|---|
| detector fp32 | 19.8 | 25.9 |
| detector fp16 | 22.5 | 32.3 |
| reader fp32 | 44.4 | 31.7 |
| reader fp16 | 48.3 | 74.1 |

**Found / doesn't match the plan**
- The reader input is 224 (plan right; cubevision's `spec.json` says 192, which is stale).
- Use fp32 on this Mac: the fp16 reader is slower on CoreML and its orientation can be off by up to 120°.
- Orientation (for wide/slice moves) needs a per-camera camera→cuber rotation. See notes §7.3.
- The still-gate and frame merging are per stream in cubevision; they need adapting for two cameras (notes §7.4).

**Gotcha**
- macOS sets the `hidden` flag on files uv writes inside `~/Documents` (iCloud-synced), and Python 3.12 skips
  hidden `.pth` files, so `import dualcam` failed after every reinstall. Fixed for good: the venv lives at
  `~/.local/share/venvs/dualcam` and `.venv` is a symlink to it. Tests don't depend on it (`pythonpath = ["."]`).

## Milestone 1: Two-camera capture ✅ (2026-12-01)

**Works**
- `dualcam cameras` lists cameras by name; `--check` opens each index, measures it and shows a labelled snapshot.
  OpenCV's index order = AVFoundation devices sorted by unique ID: **0 = iPhone, 1 = FaceTime** (checked).
- `dualcam record --scramble "..."` (defaults `--cam0 facetime --cam1 iphone`, 1280x720 @ 30): preview side by
  side, space starts/stops, q quits. Each camera on its own thread, stamped with `time.monotonic_ns` on delivery;
  latest frame kept for the preview; while recording, every frame goes to a per-camera encoder thread.
- Writes `data/sessions/<timestamp>/` with `cam0.mp4`, `cam1.mp4` (H.264 `avc1`), `timestamps.csv`,
  `session.json`, and `report.json`.
- `dualcam report <session>`: fps and interval jitter per camera, sampling phase, and the **skew**: the lag
  between cameras for the same motion, from cross-correlating each video's motion, overall and per 5 s window.
- 34 tests (synthetic lags recovered within 4 ms; end-to-end recording with two fake cameras).

**Numbers (headless runs, no cube, 2026-12-01)**

| Run | cam0 FaceTime | cam1 iPhone | Skew (cam1 − cam0) |
|---|---|---|---|
| 20 s | 29.99 fps, p95 37 ms, max 134 | 30.00 fps, p95 43 ms, max 140 | +65 ms (corr 0.71) |
| 30 s | 29.98 fps, p95 38 ms, max 74 | 30.00 fps, p95 40 ms, max 89 | −52 ms (corr 0.39), windows 0 / 0 / −52 |

- Both cameras hold 30 fps together at 720p; encoders keep up (backlog ≤ 8 frames); no frame lost in the pipeline.
- The iPhone has a ~60 ms hitch about once a second (one late frame), still 30 fps on average.
- **Skew not yet measured reliably**: whatever happens to be in front of the cameras gives inconsistent answers.
  Needs a recording where both cameras see the same cube motion.

- The headless skews above were noise (no shared motion); the real recording below supersedes them.

**Real solve** (`data/sessions/20261201-155609`, 12.6 s, sync shake at ~2.6–3.6 s, then solve)

| | cam0 FaceTime | cam1 iPhone |
|---|---|---|
| fps | 29.99 | 29.84 |
| interval p50 / p95 / max | 33.3 / 36.3 / 72.3 ms | 33.4 / 37.9 / 96.0 ms |
| long gaps | 1 | 5 |

| Lag of cam1 vs cam0 (motion cross-correlation) | Lag | Correlation |
|---|---|---|
| sync shake (0–4 s) | −15.3 ms | 0.59 |
| solve (4–12.6 s) | +16.2 ms | 0.86 |
| whole recording | −13.0 ms | 0.62 |

- **Skew is within ±16 ms, about ±½ frame: under the 50 ms target with no correction.** The spread (~31 ms) is
  one frame at 30 fps, the resolution limit of this measurement. The iPhone does not arrive noticeably late.
- Decision: use the arrival timestamps as recorded; keep the measured lag in `report.json` and only apply it if a
  later session shows a steady offset of more than one frame.
- Preview window and space key worked in the real recording.
- Only one real recording so far; re-check the lag on the Milestone 2 sessions.

## Milestone 2: Readings from both cameras: built, first real numbers (2026-12-01)

**Works**
- Ports from cubevision, checked against its own fixtures: letterbox / unletterbox / reader crop / square crop
  (bit-exact), box tracker and batch follower with the second look for small cubes (same boxes and same looks asked),
  reader output → readings thresholds (bit-exact), motion meter. Model wrappers reproduce cubevision's
  `reference.json` outputs within 1e-4.
- `dualcam read <session>` → `readings.jsonl` (per frame per camera: crop, motion, still, raw outputs, faces read;
  the first 150 cube frames per camera also read mirrored, for the mirror test in the decoder), `debug_camN.mp4`,
  `coverage.json`. `dualcam coverage <session> [--window ms]` recomputes the report.
- Detector on the CPU (faster there); reader on CoreML, falling back to the CPU if CoreML fails a run (it failed a
  detector batch once, intermittently).
- 175 tests.

**First session** (`20261201-155609`, 12.6 s; looks like solved → scramble, to confirm)

| | cam0 Mac | cam1 iPhone |
|---|---|---|
| cube found | 100 % | 94 % |
| usable frames (≥ 1 face read) | 80 % | 31 % |
| faces per usable frame | 1.6 | 1.2 |
| processing speed | 7.8 fps | 9.5 fps |

Coverage (250 ms windows, % of windows where the face was read):

| | U (white) | R | F | D (yellow) | L | B |
|---|---|---|---|---|---|---|
| cam0 | 4 | 22 | 29 | 100 | 37 | 37 |
| cam1 | 29 | 14 | 12 | 37 | 8 | 27 |
| either | 31 | 35 | 37 | 100 | 43 | 53 |
| only cam1 | 27 | 14 | 8 | 0 | 6 | 16 |

- Windows with ≥ 3 faces read (either camera): 73 %.
- **The iPhone adds what the Mac misses: white (the bottom face while solving) 4 % → 31 %, B 37 % → 53 %.**
- The iPhone was aimed too high (cube often cut off at the bottom of its frame): it should do much better placed
  low and to the side, aimed at the cube.
- "Read" is not "read right": correctness is measured in Milestone 4 against known moves.

## Decisions (2026-12-01)

- **Offline first.** Reconstruction runs after the solve from the saved videos; nothing needs to run live.
- **Mac camera (cam0) is the main source and the reference clock.** The iPhone (cam1) is a helper: its
  timestamps are shifted onto the Mac's clock by a delay measured from the two videos after the solve (start each
  recording with three sharp shakes of the cube visible to both cameras). If that delay drifts within a solve,
  switch capture to AVFoundation directly for per-frame capture times (OpenCV gives none: `POS_MSEC` is −1).
- **Milestone 6 (live mode) is deferred**, kept as a later idea, not dropped.
