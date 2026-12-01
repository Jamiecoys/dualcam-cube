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
- macOS sets the `hidden` flag on the venv's `.pth` files (iCloud-synced `~/Documents`?), and Python 3.12
  then skips them, so `import dualcam` fails. Fix: `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`.
  Tests don't depend on it (`pythonpath = ["."]`).

## Milestone 1: Two-camera capture: not started
