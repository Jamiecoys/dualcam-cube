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

**Second session, iPhone moved** (`20261201-161226`, 35 s, solve only)

| | cam0 Mac | cam1 iPhone |
|---|---|---|
| cube found | 100 % | 100 % |
| usable frames | 85 % | **57 %** (was 31 %) |
| faces per usable frame | 2.0 | 1.5 |

| Coverage % | U (white) | R | F | D (yellow) | L | B |
|---|---|---|---|---|---|---|
| cam0 | 12 | 35 | 48 | 87 | 60 | 31 |
| cam1 | 31 | 43 | 34 | 43 | 26 | 31 |
| either | 38 | 70 | 65 | 93 | 65 | 57 |
| only cam1 | 26 | 35 | 18 | 6 | 6 | 26 |

- Windows with ≥ 4 faces read: 67 % (was 29 %). Skew: +14 to +33 ms across windows.
- Reading speed 4.8–6.4 fps (other work on the machine at the same time).

## Milestone 3: Cube model ✅ (2026-12-01)

**Works**
- `dualcam/cube/state.py`: 54 stickers in the reader's layout; every move (faces, wide, M E S, x y z, with 2 and ')
  derived from 3D geometry (sticker positions and normals rotated −90° about the layer's axis), no tables.
- `dualcam/cube/notation.py`: parser (parentheses group, `//` comments, curly apostrophes, `r` = `Rw`, `R3` = `R'`
  as Cube Academy writes it), format, invert, simplify (merges across commuting moves on one axis).
- 137 cube tests: every move⁴ = identity and move·inverse = identity (54 moves); random alg·inverse = identity;
  orders (sexy 6, Sune 6, T-perm 2, R U 105, R2 U2 6); Cube Academy's T, Sune, Anti-Sune, H, Z, Ua, Ub, Aa touch only
  the last layer; slice/wide/rotation identities; simplify keeps the state on 300 random algs; **all 29 states of
  cubevision's StickerCube fixture match exactly** (every move family, a 20-move scramble, rotation-heavy algs).
- Cube Academy algs saved in `docs/cube-academy-algs.md` (all 21 PLL, ~25 of 57 OLL; names to confirm in M5).

**Not yet done**
- **cubing.js comparison** on 300 random algs is written (`tests/test_cube.py`, `scripts/cubingjs/`) but skipped:
  installing the `cubing` npm package was blocked by the permission check. Needs
  `cd scripts/cubingjs && npm install`.

## Milestone 4: Two-camera decoder: works end to end; evaluation needs more recordings (2026-12-01)

**Works**
- numpy port of cubevision's beam decoder (`dualcam/decode/`): turn sequences with slices, readings merged per
  camera, forward beam from the start state, backward beam from the end state, joined where they meet, bridged
  across gaps (≤ 6 turns), "nothing moved" gates with a free decode as fallback.
- Two cameras: weights and gates per camera; a camera that saw nothing move forbids turns across the other camera's
  readings too; consecutive readings from different cameras allow at least one turn.
- Session level (`dualcam decode`, `dualcam eval`): finds the hold the scramble was done in (24 tried), whether the
  recording includes the scramble (starts solved), and when the scrambled state is shown (the pause before the solve);
  decodes the scramble part and the solve part separately.
- Orientation → the cuber's notation: each camera's rotation learnt during the scramble (hold known); the camera
  whose orientation fits that hold best drives the holds (the other fills gaps); rotations between holds; a rotation
  merged with adjacent turns into a wide move or slice. Checked: the written solve replays to solved (on the cube
  model; property test on 20 random cases).
- Tests: synthetic two-camera decodes recover 12-move scrambles exactly, move times within 100 ms.

**Numbers** (session `20261201-161604`: solved → scramble → solve, scramble done holding **yellow top, green front**)

| Cameras | Scramble part (19 moves, known) | Solve part |
|---|---|---|
| both | **exact** (edit distance 0), beams met, 77 % stickers agree | followed to solved, 69 moves, 79 % agree |
| Mac only | **exact** (0) | not run yet |
| iPhone only | not followed (62 off) | not run yet |

- Hold found automatically (`x2 y2`, fit −3.3), scrambled state seen 24.0–28.25 s.
- Decode time with beam 1024: ~2.5 min for 51 s of video (both parts, both cameras).
- Session `155609` is not usable as ground truth (recording stopped before the scramble finished); session
  `161226` (solve only) does not decode: its start state is not known (the cube may not have been in the scramble's
  state when it started).

**Evaluation on 6 scramble + solve recordings (2026-12-01)**

Scramble part (known moves; edit distance after simplifying, "exact" = 0):

| Session | Both cameras | Mac only | iPhone only |
|---|---|---|---|
| 161604 | exact | exact | not followed |
| 173029 | exact | exact | 16 off |
| 173150 | 46 off | 18 off | 37 off |
| 173422 | exact | 57 off | 37 off |
| 172915 | scramble not done as written (no hold fits, −8.6) | | |
| 173306 | scramble not done as written (40 of 54 stickers differ) | | |

- **Both cameras: 3 of 4 valid scrambles exact; Mac alone 2 of 4; iPhone alone 0.** In 173422 the iPhone (out of
  focus) still turned a 57-off Mac decode into an exact one.
- 2 of 6 scrambles were not done as written: the live scramble check (timer app) now catches this before solving.
- Solve part (no ground truth; "followed" = a consistent path to solved): both 4 of 6, Mac alone 5 of 6. In 173422 the
  blurry iPhone stopped the two together from following the solve that the Mac alone followed (86 % agree): when the
  two together fail, the decoder now tries each camera alone and keeps the best.
- Verdict on the milestone's test: two cameras beat either alone on the scramble ground truth (3/4 vs 2/4 vs 0/4),
  on few sessions; more typed ground truth for solve parts would settle the rest.

**Not met yet: "on at least 5 real solves, both cameras clearly beat either alone"** (see the evaluation above:
4 usable ground-truth scrambles so far)
- One ground-truth case so far, and on it the Mac camera alone is already exact: no evidence yet either way.
- Needed: more recordings of *scramble + solve* (start solved), ideally with typed solutions, and harder cases.
- Decoder output has cancelling pairs (R R') before simplification: misreads "explained" by a turn and its undo.
  The move cost (1.8, cubevision's) was not tuned: one case is too few.

## Milestone 5: CFOP analysis and replay: first version working (2026-12-01)

- `dualcam/analysis/cfop.py`: cross (colour found, not assumed), 4 F2L pairs, OLL, PLL by simulating the solve;
  per stage time, recognition (pause before), moves, TPS. On the session above: white cross, 69 moves, 21.19 s;
  cross 2.90 s / F2L 3.33, 4.88, 4.47, 0.60 s / OLL 2.02 s / PLL 3.00 s.
- `dualcam/analysis/cases.py`: OLL / PLL named by which of the cuber's **Cube Academy** algs solves the case (every
  hold, every AUF). All 21 PLLs covered; their names settled by simulation against one standard alg per case (the
  site's page order had 4 wrong). On the session above: OLL "T shape 2" = `R U R' U' R' F R F'`, PLL **Ub**; both
  visible in the decoded moves.
- `dualcam ui`: local page (FastAPI + cubing.js twisty-player): session history; both videos synced on the session
  clock; 3D replay following the video (starts from the scramble in the cuber's hold, ends solved); moves in the
  cuber's notation, click to seek; CFOP splits; OLL / PLL; how well each part was followed.
- `dualcam analyse <session>` redoes notation / CFOP / cases from a saved decode (seconds, no decoding).
- Not yet: optimal cross / F2L suggestions (optional item); OLL names only for the ~25 Cube Academy OLL algs read.

## Decisions (2026-12-01)

- **Offline first.** Reconstruction runs after the solve from the saved videos; nothing needs to run live.
- **Mac camera (cam0) is the main source and the reference clock.** The iPhone (cam1) is a helper: its
  timestamps are shifted onto the Mac's clock by a delay measured from the two videos after the solve (start each
  recording with three sharp shakes of the cube visible to both cameras). If that delay drifts within a solve,
  switch capture to AVFoundation directly for per-frame capture times (OpenCV gives none: `POS_MSEC` is −1).
- **Milestone 6 (live mode) is deferred**, kept as a later idea, not dropped.

## Open threads (2026-12-01, end of session)

Changes made by Gemini (reviewed, committed with this note):
- **C beam search** (`dualcam/decode/_beam.c`, compiled `_beam.so`, used by `beam.py` when present): checked on real
  readings (161604 scramble part): identical moves, times and agreement to the numpy version, ~15× faster (3.2 s vs
  47 s). The `.so` is gitignored: rebuild with `cc -O3 -shared -fPIC -o dualcam/decode/_beam.so dualcam/decode/_beam.c`
  (exact original build command not recorded).
- **Persistent processing worker** (`dualcam/ui/worker.py`, `jobs.py`): models stay loaded between solves. Fixed:
  stray prints now go to stderr so they can't break the JSON replies (test `tests/test_worker.py`).
- **PLL skip with an AUF** named "skip" (with test). Scramble mismatch flagged on timer-only recordings.
- **Validated (2026-12-01, later):**
  1. Reader shortcuts (detector every 4th frame, reader skipped on still frames, one shared model): re-read of 161604
     in ~3.5 min (3058 frames, ~14 fps vs 4.8-6.4 before); scramble part still **exact** (both cameras and Mac
     alone), solve followed (69 moves, 78 % agree); coverage unchanged (Mac usable 78.9 → 79.4 %, iPhone 51.6 → 51.1 %).
     That run actually used motion ≤ 0.008 and ≤ 3 skips. Gemini's 0.022 / 6 skips (first hidden by a stale .pyc
     of the same size and mtime) re-checked on 161604: 1021 frames reused instead of 233, scramble part still exact
     (both and Mac alone); but 137 reused frames were moving (> MOTION), so the threshold is now MOTION (0.02),
     6 skips kept. CoreML model cache kept.
  2. Relaxed still gate: identical on all 12 decodes (4 ground-truth scrambles × both / Mac / iPhone): harmless, no
     gain shown yet. (In this run 161604 Mac-only was 18 off with default options, not exact as in the eval table.)

## Wishlist features (2026-12-01, evening)

- **Case pictures** (`analysis/diagrams.py`, `/api/case/{oll|pll}/{name}.svg`): top view, yellow top / green front,
  set up by undoing the cuber's alg; PLL arrows (U turn after the alg chosen to leave fewest pieces moving); every
  picture names back to its own case (21 PLL, 57 OLL). Shown next to case names on the solve page.
- **Last layer per look** (`analysis/lastlayer.py`, `analysis.last_layer`): 2-look split at the longest pause after
  the first look's goal; each look's case, shape (dot / L / line, headlights / diagonal) and verdict: clean (also
  another of the cuber's algs, either hand), several algs, wrong alg then a fix, slip (or misread), not one of the
  cuber's algs. Compared as centre-frame face turns in every hold, so notation off by a rotation does not matter.
  On 8 real solves 13 of 16 looks are the cuber's alg; a left-hand Sune for Anti-Sune recognised.
- **Cases page** (`/cases`, `analysis/library.py`): library of all cases with stats from solves and practice;
  trainer: recognition (picture at a random U turn, no arrows, pick the name) and execution (face-turn setup, space
  timer); results in `data/practice.jsonl`.
- **WCA random-state scrambles** (`cube/scramble.py`, `kociemba` dependency), random moves as fallback.

## Session 2026-12-02 (night): tracking and replay

- **Own algs per case** (cases library, `data/algs.json`), checked on the cube model, used in verdicts.
- **Real start for mismatched scrambles** (`decode/session.py`): timed solve whose cube was not scrambled as
  written: followed backwards from solved to the real start (`backward_states`), kept as `start_scramble` (kociemba)
  for re-analysis and replay. Plus Gemini's one-move scramble recovery when still not followed.
- **Turn merging**: same-layer turns ≥ 250 ms apart are not merged (Sune's R' | Nb's R'); Gemini's fix re-splits on
  unsimplified moves when OLL / PLL comes out empty; `lastlayer.pll_in_oll` splits off a PLL alg found whole in OLL.
- **Wider beam** (×4) as a last retry for a solve not followed (fixed 1 of 4).
- **Notation frame** (`analysis/frame.py`): cross colour down; per step the cameras' front by default, overruled by
  B turns after the cross (cost 6) only; L turns are normal (left-hand pairs); back slots stay back slots; wide moves
  written plainly in cross / F2L; last-layer steps snapped to the cuber's alg (fewest U turns, rotation = 1 U).
- **Replay** (`analysis/view.py`, solves page): plays the written moves (cross down, wide moves as wide); 3-step
  colour slider (step only / step + dimmed / full); move-by-move scrubber; follow camera removed.
- **Triggers** bracketed (sexy, inverse sexy, sledge, hedge, left mirrors), `analysis/triggers.py`.
- **App**: mark a solve invalid (✕ in side lists, out of all stats); camera Turn off / on (`data/cameras_off.json`).
- **Tried and dropped**: reading every frame (no gain); Gemini's alg bridge (30 % slower, no gain), lenient scramble
  fit (passed a 16-sticker mismatch), custom scramble net (user prefers cubing.js 2D).

Open items: 4 solves still not followed (17:51, 20:46, 21:31 at 9 fps, 21:38); 18 of 70 last-layer steps still
written with a rotation; user stress-tests with one camera (iPhone covered) and wants that robust.
