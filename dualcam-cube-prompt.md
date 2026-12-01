# DualCam Cube: a Rubik's Cube solve tracker using two cameras

> Paste everything below into an AI coding assistant, in an empty project folder.

---

## Prompt

I want to build a Rubik's Cube solve tracker that uses **two cameras at once**: my laptop webcam and my phone camera. It should reconstruct every move of a 3x3 speedsolve and give me CFOP stats. It must work with an ordinary cube (no Bluetooth smart cube).

Before writing code, ask me:
1. Am I on macOS or Windows?
2. Is my phone an iPhone or an Android?
3. Does my laptop have a GPU I can use (NVIDIA, Apple Silicon, Intel Arc), or should we plan for CPU only?

Then follow the plan below **one milestone at a time**. At the end of each milestone, stop, show me how to run it, and wait for me to test it on my real cube before moving on. Keep a `PROGRESS.md` updated with what works, what doesn't, and the measured numbers.

### Background: prior work to learn from

Clone these into `refs/` (gitignored) and read them before designing anything:

- **https://github.com/10FX/cubevision** (Apache-2.0, so code and models can be reused with attribution). This is the main reference.
  - Pipeline: an SSDLite320 detector finds the cube box in the frame. A MobileNetV4 "reader" takes a 224×224 crop (1.5× the box's longer side) and outputs `present` (6), `stickers` (6×9×7: 6 colours + "hidden"), `turning` (1) and `orientation` (3×3).
  - Faces are identified by their **centre colour**, so readings are in cube coordinates. The reader only knows a face "up to a quarter turn", and the decoder resolves the rotation.
  - Moves are found by **beam search over cube states**, not by detecting turns. Video mode searches forward from the scramble and backward from the solved cube until the two meet. Every face reading has a fixed probability of being garbage, so one confident misread can't eliminate the true state. When a crop didn't change between readings, no turn is allowed.
  - Read `crates/cube-decode` (decoder, live tracker, orientation → wide/slice moves), `crates/cube-infer/src/output.rs` (thresholds for using a reading), `training/cubevision/export.py` (model input/output spec: input `image`, NCHW, range [0,1]) and the metadata JSON inside the models zip.
  - Models: `cubevision-models-v7.zip` from its GitHub releases (detector + reader, fp32 for CPU, fp16 for GPU).
  - Their accuracy: 31 of 39 synthetic solves reconstructed exactly. The released models were trained **only on Blender renders**, so real footage is the weak point.
- **https://github.com/thomasjchung/RubixCube** ("CFOP Coach", TypeScript, **no licence**: ideas only, don't copy code). It has useful ideas for the CFOP review (exact cross solver, F2L insertion search, 2-look OLL/PLL recognition by simulation), for hands-based timer start/stop with MediaPipe, and for a classic OpenCV sticker-grid detector.
- **https://github.com/daniii7791/Cube-Solve-Reconstruct-App** (Python, **no licence**: ideas only). It shows that detecting turns directly is weak (about 60% move accuracy). Its useful idea is timing a known move list against video with Viterbi alignment.

### Core idea of my version

A single camera fails because hands cover stickers and it can't see the back faces. Because the readings are in **cube coordinates** (identified by centre colour), readings from both cameras can go into **the same decoder** with no geometric calibration between the cameras. Each timestamped reading from either camera simply scores candidate cube states. Placement: laptop camera in front, phone opposite, low and to one side, so between them they see nearly all 6 faces (especially B, L and D).

### Tech stack

- Python 3.12+, managed with `uv`
- `opencv-python` for capture, `onnxruntime` (with the right execution provider for my hardware) for the cubevision models, `numpy` for the decoder
- Phone used as a second **system webcam** (Continuity Camera on macOS; Phone Link, DroidCam or Camo on Windows), so both cameras are captured by one process on one clock. Only fall back to streaming over the network (e.g. WebRTC or an IP-webcam app) if that fails.
- Replay and stats UI: one local HTML page using the `cubing` npm package's `<twisty-player>` (or a link to alg.cubing.net), served by a small FastAPI app
- `pytest` for everything in the cube model and the decoder

### Project layout

```
dualcam/
  capture/      # multi-camera capture, timestamps, recording
  vision/       # detector + reader wrappers (ONNX), crop logic, reading objects
  cube/         # 54-facelet state, moves (faces, wide, slices, rotations), parsing, scrambles
  decode/       # offline beam-search decoder, live tracker (later)
  analysis/     # CFOP split, per-stage time / moves / TPS, recognition time
  ui/           # FastAPI + static replay page
  cli.py        # `dualcam record`, `dualcam read`, `dualcam decode`, `dualcam live`
tests/
data/           # gitignored: recordings, readings, models
refs/           # gitignored: cloned reference repos
NOTICE          # attribution for cubevision (Apache-2.0)
```

---

## Plan

### Milestone 0: Setup and references
- Scaffold the project with `uv`, `pytest` and `ruff`.
- Clone the refs, download and checksum the v7 models, and write `docs/notes-from-refs.md` summarising the model I/O spec and decoder design actually found in the code (don't guess).
- **Done when:** `pytest` runs, the models load in onnxruntime and their input/output shapes are printed and match the metadata.

### Milestone 1: Two-camera capture
- `dualcam cameras` lists the cameras. `dualcam record --scramble "..."` records both streams into `data/sessions/<timestamp>/`, with `cam0.mp4`, `cam1.mp4`, a per-frame timestamp CSV (one monotonic clock, set at capture time), and `session.json` (scramble, camera names, resolution, fps).
- Each camera runs in its own thread and always keeps only the latest frame.
- A preview window shows both feeds side by side. Space starts and stops recording.
- **Done when:** I can record a 20-second solve on both cameras and the measured timestamp skew between cameras is reported (aim for under 50 ms) along with the actual fps of each.

### Milestone 2: Readings from both cameras
- Wrap the detector and reader. Port cubevision's crop, letterbox and "second look" logic for small cubes.
- `dualcam read <session>` writes `readings.jsonl`. Each line holds: camera id, timestamp, box, per-face `present`, per-sticker colour probabilities, `turning`, orientation, and whether the crop moved since that camera's last frame.
- Debug tool: an annotated video per camera with the box and the faces read.
- Report per camera: % of frames with a cube, % with usable readings, and which faces each camera sees. Also report **coverage**: the % of time windows where each face was seen by at least one camera.
- **Done when:** the coverage report on a real solve shows the second camera adding faces the first one misses.

### Milestone 3: Cube model
- A 54-facelet state with every move (U R F D L B, wide moves, M E S, x y z, with prime and double variants) derived from 3D geometry rather than hand-written tables. Includes an alg parser, inverse and simplify.
- **Done when:** property tests pass: every move to the power 4 is identity, inverses work, known algs (T-perm, Sune, sexy move ×6) behave correctly, and results match cubing.js for random algs.

### Milestone 4: Offline decoder for two cameras (the core)
- Input: the scramble plus the merged readings from both cameras sorted by time. Output: a timed move list.
- Forward beam from the scrambled state and backward beam from the solved state. At each reading, every state can stay the same, make one turn, or make a few if enough time has passed. States are scored by log-likelihood against the reading, with:
  - a per-face "garbage" probability so a bad reading can't eliminate the truth
  - no turn allowed between two readings from the same camera if its crop didn't move
  - face rotation resolved by the state (the reader is only correct up to a quarter turn)
  - readings from both cameras landing in the same time window **combined into one score**
- Join the two beams where they meet. If they don't meet, bridge the gap with up to 8 moves or report it.
- Recover wide and slice moves from the orientation output (cubevision's L + x = Rw rule).
- **Evaluation harness:** `dualcam eval` compares against a ground-truth move list I type for each test session, and reports exact match, edit distance and gaps. Run it three ways: **cam0 only, cam1 only, and both**, so the benefit of two cameras is measured, not assumed.
- Also test against cubevision's synthetic fixtures where possible.
- **Done when:** on at least 5 of my real solves, using both cameras clearly beats either camera alone, with the numbers in `PROGRESS.md`.

### Milestone 5: CFOP analysis and replay
- Split the solve into cross, the 4 F2L pairs, OLL and PLL by simulating the state. Report time, moves, TPS and recognition (pause) time per stage, plus the OLL/PLL case names.
- A local page showing the solve replay synced to both videos, with stage splits and a session history.
- Optional: suggest an optimal cross and better F2L insertions (my own implementation, inspired by CFOP Coach).

### Milestone 6: Live mode
- Live tracker: a hypothesis set extended each frame with ~10 frames of delay, then commit the leading hypothesis (see cubevision's live tracker).
- Hands-based timer start and stop with MediaPipe.
- **Done when:** a slow solve tracks live with both cameras, and latency and accuracy are measured.

### Milestone 7: Fine-tune on my own footage (the biggest expected accuracy gain)
- Every solve that decodes correctly (or is corrected with a typed move list) gives a known cube state at every frame, so the frames become labelled real-world training data **for free**, from both angles.
- Build a dataset exporter, then fine-tune the v7 reader using cubevision's `training/` code as the base. Re-run `dualcam eval` before and after.

---

## Working rules
- Measure, don't assume: every milestone ends with numbers from my real recordings.
- Keep `PROGRESS.md` and `docs/` current. Commit at each milestone.
- Keep the cube model and decoder pure and fully unit-tested. Keep vision and IO thin.
- Never copy code from the two unlicensed repos. Port from cubevision with attribution in `NOTICE`.
- If something in the refs contradicts this plan, tell me and propose a change rather than silently deviating.
