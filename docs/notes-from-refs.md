# Notes from the reference repos

Read from the cloned code in `refs/` on 2026-12-01 (cubevision at release v0.5.0). Everything below is from the
code or the shipped metadata. Where the plan or cubevision's own docs disagree with the code, it says so.

## 1. Models (`cubevision-models-v7.zip`)

Release asset, identical in v0.2.0–v0.5.0. Zip sha256 `e8097c6c…5c32b3` (pinned in `dualcam/vision/models.py`).
Every `.onnx` matches the sha256 in its JSON. Apache-2.0 (`LICENSE.txt` in the zip).

| File | Size | Use |
|---|---|---|
| `cube-detector.fp32.onnx` | 9.0 MB | "lite" variant: CPU |
| `cube-detector.fp16.onnx` | 4.6 MB | "full" variant: GPU |
| `cube-reader.fp32.onnx` | 40.3 MB | "lite" variant: CPU |
| `cube-reader.fp16.onnx` | 20.4 MB | "full" variant: GPU |

Note that fp16/fp32 is **not** selected by name: `variants.full` is fp16 and `variants.lite` is fp32
(`crates/cube-infer/src/models.rs`: `Precision::Fp16 → full`).

### Detector (`cube-detector.json`, `training/cubevision/export_detector.py`, `training/spec.json`)

- Input `image`: `[N, 3, 320, 320]` float32, RGB, range 0..1, NCHW.
- The whole frame is **letterboxed**: longer side fitted to 320, bars filled with grey **0.5**, pixels
  area-averaged (`geometry.rs::letterbox`, span = round(1/scale) pixels square averaged).
- Outputs `box [N, 4]` (x0 y0 x1 y1 as shares of the 320 square, can pass its edges; covers the whole cube
  including hidden pieces) and `score [N, 1]`.
- `threshold` 0.5. `cropMargin` 1.5.
- Validation (synthetic): precision 0.92, recall 0.77, IoU 0.64, crop OK 0.75.

### Reader (`cube-reader.json`, `training/cubevision/export.py`)

- Input `image`: `[N, 3, 224, 224]` float32, RGB, 0..1, NCHW; the model normalizes internally.
  **`training/spec.json` says 192: that is stale.** Both v7 variants are 224 (backbone `mobilenetv4_conv_medium`).
- Outputs (all already probabilities, temperature 1.0):
  - `present [N, 6]`: probability that the face whose **centre has colour k** can be read.
  - `stickers [N, 6, 9, 7]`: per face k (by centre colour), cell i: 6 colours + "hidden" (class 6). Sums to 1.
  - `turning [N, 1]`: probability a layer is mid-turn.
  - `orientation [N, 3, 3]`: rotation taking the WCA directions of the centres (white +y, red +x, green +z) to
    the camera frame (x right, y up, z towards the viewer), **for that crop**.
- The ONNX graph declares some output dims symbolically (`Sigmoidpresent_dim_1`, …); real runs give the
  shapes above. `dualcam models` checks both.
- `cells: "cube"`: stickers come in cube order as the centres seen orient the cube ("ordered" reader).
- Validation (synthetic val set): sticker acc 0.76, **face exactly right 0.37**, present acc 0.89, turning acc
  0.82, orientation median error 8.2°. A single frame is weak evidence; the decoder is what makes it usable.
- **The fp16 reader disagrees with fp32 on orientation by up to 120° on some images** (`agreement_with_fp32`).
  Combined with the timing below, use **fp32** on this Mac.

### Colour / face order (`training/spec.json`, `cube-core`)

Faces `U R F D L B` = colours `white red green yellow orange blue` (index k is both). Stickers: 9 per face, row
by row as seen from outside; U with B at the top, D with F at the top, side faces with U at the top.

### Crop for the reader (`geometry.rs::reader_crop`, `square_crop`)

Square of side `max(w, h) × 1.5` around the box centre, resampled to 224 with an **area average** when
shrinking; parts past the frame edge are filled by **repeating edge pixels** (not grey). A box non-finite or
>64× the frame gives a black square.

### Second look for small cubes (`crates/cube-infer/src/follow.rs`)

- `SMALL_CUBE = 0.25`: a box whose longer side is under 25 % of the frame's longer side is "small".
- `ZOOM = 4`: detect again inside a square of 4× the box around its centre, letterboxed the same way, grey past
  the frame. When the cube is not found at all but the followed box is small, the second look goes around the
  followed box.
- `BoxTracker`: keeps the box for 8 frames after losing the cube; smooths with `follow = 0.6` when IoU ≥ 0.3
  with the last box, else jumps.
- `CubeFollower(every)`: video mode runs the detector on every frame (`every = 1`); live mode only every 3rd
  frame while the reader keeps reading the cube.

### Measured on this Mac (M2, onnxruntime 1.32, batch 2, `dualcam models`)

| Model | CPU | CoreML EP |
|---|---|---|
| detector fp32 | 19.8 ms/img | 25.9 ms/img |
| detector fp16 | 22.5 ms/img | 32.3 ms/img |
| reader fp32 | 44.4 ms/img | 31.7 ms/img |
| reader fp16 | 48.3 ms/img | 74.1 ms/img |

Rough numbers from a 5-run dummy benchmark. Proper batch benchmarks come in Milestone 2.

## 2. From model output to readings (`crates/cube-infer/src/output.rs`)

Per frame:
- Frame dropped if `turning > 0.5` **unless** the crop is still (motion says nothing moved).
- Face kept if `present ≥ 0.5`.
- Sticker dropped (None) if `p(hidden) > 0.5`. Otherwise colours renormalized given seen and floored:
  `p' = 0.02 + (1 − 6·0.02) · p_c / (1 − p_hidden)`.
- Face dropped if its **confidence** (mean over seen non-centre cells of the top colour probability) `< 0.6`.
- If the reader is ordered and **more than one** face is read, each face gets a rotation prior
  `[0.97, 0.01, 0.01, 0.01]` (identity rotation likely). A face read alone keeps its rotation free.

### Motion (`crates/cube-decode/src/motion.rs`, `pipeline.rs`)

- Crop → grey 24×24 thumbnail (every 2nd pixel, mean per cell). Motion = mean |Δ| between consecutive
  thumbnails, scaled to per-1/30 s.
- A frame is **still** if `motion ≤ 0.02` and `turning ≤ 0.15`. Cube just re-found → "unknown" (counts as
  moving).

### Merging frames (`pipeline.rs::merge_readings`)

Consecutive frames whose **signature** (centres + argmax colour per cell, `.` for hidden) is identical merge
into one `Reading {from, to, faces (probabilities averaged), moved}`. `moved` = anything moved since the
previous reading began. Frames with no face set `moving = true` and are skipped.

## 3. Offline decoder (`crates/cube-decode/src/decode/`)

State: 54 colours. 18 face moves `U U2 U' R … B'`. `ROT[4][9]` maps reading cells to face stickers for the 4
face rotations.

**Defaults (`DecodeOptions`)**: beam 1024; deep 64 (states that try 3 turns); deeper 8 (states that try 4);
`move_cost` 1.8; slices on, `slice_cost` 2.2; `misread` 0.5 (video; live uses 0.15); `correlation` 300 ms;
`fresh` 0.5; `alike_share` 0.5; `still` true. `MIN_TURN_MS = 70`.

**Score of a reading for a state** (`prepare.rs::likelihood_above`): for each face, best over the 4 rotations of
`Σ_cells log p(colour of state) + log p(rotation)`, then `logaddexp(best + log(1−misread), log(misread) + n·log(1/6))`.
A misread face is as likely as random colours, so it can never rule out the truth.

**Plan** (`decode/mod.rs::plan_decode`):
- Readings with no seen cell are dropped; their `moved` folds into the next.
- **Weight** of reading k: `min(1, (to − from + gap + 1) / 300ms)`; if it is not "alike" the previous one
  (≥ 50 % of stickers agree), at least 0.5.
- **Fits** (max turns before reading k): 0 if `still` and `moved == false`; else `1 + floor(gap / 70 ms)`,
  capped at 4 in the pass (3 for the backward first step).

**Passes**: forward from the scrambled state, backward from solved over the reversed readings (turns undone),
run in parallel. Candidates expanded best-first per length (0..4 turns), Zobrist hashes dedupe, a min-heap keeps
the beam. Branch-and-bound with per-face upper bounds (`rest_bounds`).

**Join**: at each reading, states in both beams → total = fwd + bwd − that reading's own score; best wins. If the
beams never meet: try the 6 longest time gaps (ordered by best possible score), `bridge` from the top-16 states
each side with ≤ min(fits, 8) turns. Else return the moves on both sides and report a gap.

**Gated vs free**: when any reading has `moved == false`, it decodes both with and without the still-gate (in
parallel) and keeps the gated one if it solved the cube, else the better one.

**Timing of moves**: the turns of a step are spread evenly between the previous reading's `to` and this
reading's `from`. `explain()` re-scores: agreement = share of read stickers whose argmax matches the path.

## 4. Orientation → rotations, wide moves, slices (`crates/cube-decode/src/orientation.rs`)

- Camera is assumed fixed relative to the cuber: one rotation **K** (cuber frame → camera frame), learnt while the
  cube is held as scrambled.
- In the cuber's frame, orientation is snapped to the 24 holds with hysteresis: accept within `ACCEPT = 35°`,
  new hold must last `MIN_HOLD = 150 ms`.
- A hold change is a rotation (x, y, z…). A rotation within `TOGETHER = 250 ms` of a turn combines with it
  (L + x = Rw; R L' + x' = M).
- `unflip` fixes orientation readings that flip (cost model: flip 1.0, jump 30, hand speed 0.6).

## 5. Live tracker (`crates/cube-decode/src/live.rs`, `delayed.rs`)

Hypotheses (state, score, moves); each frame extends by stay or 1 turn (2 after unreadable frames); `LIVE_MISREAD`
0.15. Moves are committed after `LAG = 10` frames when the leader beats the rest by `MARGIN = 2.0`; contradicting
hypotheses are dropped. `ScrambleFollower` tracks progress through the scramble.

## 6. The other two refs (ideas only, no licence: no code copied)

**thomasjchung/RubixCube ("CFOP Coach", TS):** cross via a full 24⁴ lookup table (optimal + other colours as a
colour-neutral hint); F2L insertion search keeping cross + solved pairs, shown from the FR angle and biased to R/U;
2-look OLL/PLL recognised by simulation with AUFs; hands-based stackmat-style timer (rest still → lift → return);
OpenCV.js shape-based face finder. Its camera tracker is admitted to fail at speedsolving pace.

**daniii7791/Cube-Solve-Reconstruct-App (Python):** YOLO11n box + ResNet-18 features + Farneback flow → turn model:
**~60 %** move recognition on held-out solves (not usable alone). Auto-timing a **known** move list with Viterbi:
79 % of turns within 4 frames. Key finding: **iPhone video has a variable frame rate**; frame indices drifted up to
22 frames until per-frame timestamps were used (accuracy 31 % → 60 %).

## 7. Where the refs bear on our plan

1. **Reader size is 224**, as the plan says (`spec.json`'s 192 is out of date).
2. **Use fp32 on this Mac.** CoreML runs the fp16 reader slower than fp32 (74 vs 32 ms), and fp16's orientation
   can be off by up to 120° vs fp32.
3. **Orientation is per camera.** Sticker readings are in cube coordinates and merge across cameras with no
   calibration, as the plan says. But the wide/slice recovery (§4) needs one fixed camera→cuber rotation K, which
   is different for each camera. Proposal: learn K **per camera** (cubevision learns it automatically during the
   scramble hold), compute hold spans per camera, and combine them (or use the camera whose orientation is more
   confident). This does not need calibration between the cameras.
4. **`moved` and merging are per stream.** `merge_readings` and the still-gate assume one camera. With two:
   merge frames **per camera**, then interleave by time; a "no turn" constraint from camera A between its
   readings t₁ and t₂ must block turns across **every** reading in [t₁, t₂], including camera B's in between.
   The decoder's `fits` must be computed from that, not from adjacent readings. To design in Milestone 4.
5. **Evidence weighting.** `correlation`/`fresh` weights assume one stream of correlated frames. Two cameras at
   the same moment are independent views, so they should be combined into one time window (as the plan says), and
   each camera's weight computed against its own previous reading.
6. **Variable frame rate.** Capture-time monotonic timestamps per frame (Milestone 1) avoid the iPhone VFR drift
   the third repo hit. Never derive times from frame indices.
