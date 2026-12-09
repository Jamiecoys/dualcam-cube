# DualCam Cube

A Rubik's Cube timer that watches your solves with two cameras, works out every move you made, and tells you where
the time went. It is built for CFOP: cross, F2L, OLL and PLL.

You time solves as you would on any timer. While you solve, both cameras record. Afterwards, each solve is decoded
into moves written in standard notation, split into its CFOP steps, and replayed on a 3D cube in sync with the videos.

## What it does

- **Timer:** hold and release space to time a solve. It also shows WCA-style scrambles, checks the cube is scrambled
  right before you start, and keeps your statistics.
- **Move decoding:** two camera angles read the cube's stickers frame by frame, and a beam search turns those readings
  into the moves you made.
- **Solve breakdown:** cross, each F2L pair, OLL and PLL, with the time, move count and turns per second of each step.
  The OLL and PLL cases are recognised by name.
- **Replay:** both videos side by side, the solve on a 3D cube, and the moves highlighted as they happen.
- **F2L advice:** for each pair, the shortest known solution and whether a different pair would have been quicker.
  This needs your own F2L algs (see below).
- **Cases page:** every OLL and PLL case you've had, your average time on each, and the slowest cases worth drilling.
- **Practice mode:** drill OLL and PLL cases. With the cameras on, it times your recognition and your execution
  separately.
- **Diagnosis:** when a solve can't be decoded, it says why, for example a low frame rate, hands hiding the cube, or a
  scramble done wrong.

## Requirements

- A Mac (camera capture uses AVFoundation).
- Python 3.12+ and [uv](https://docs.astral.sh/uv/).
- Two cameras. The setup it was built with is the Mac's built-in camera plus an iPhone through
  [Camo](https://reincubate.com/camo/). Any two cameras macOS can see will do.

## Getting started

```bash
uv sync                      # install dependencies
uv run dualcam fetch-models  # download the cube detector and reader models
uv run dualcam cameras       # list the cameras (add --check to see a snapshot from each)
uv run dualcam app           # start the timer at http://localhost:8765
```

Point the cameras at the cube from two different sides, so that between them they can see most faces. The app scores
your camera placement and tells you if it is not good enough.

Recordings are saved under `data/sessions/`, one folder per solve. They are decoded in the background after each
solve.

### Your own F2L algs (optional)

F2L advice reads your algs from `data/f2l_algs.json`. This file is kept out of git. Write each solution for the front
slots. The mirrored and back-slot versions are worked out for you.

```json
{
  "case 1": ["U R U' R'"],
  "case 2": ["y' U' L' U L"]
}
```

## Pages

| Page | What's there |
|---|---|
| `/` | The timer, the live cameras and your statistics |
| `/solves` | Every solve: videos, 3D replay, moves, splits and cases |
| `/analyse` | Trends over time: splits, move counts and turns per second |
| `/cases` | OLL and PLL cases, your algs, and practice mode |

## Command line

```
uv run dualcam record    # record both cameras without the timer
uv run dualcam read      # run the detector and reader over a session's videos
uv run dualcam decode    # find a session's moves
uv run dualcam analyse   # redo the notation, CFOP split and cases of a decoded solve
uv run dualcam report    # frame rates and camera sync of a recording
uv run dualcam ui        # open the solves viewer only, without cameras
```

Run `uv run dualcam <command> --help` for the options of each command.

## How it works

1. **Capture** (`dualcam/capture`): records both cameras with timestamps on a shared clock, so their frames can be
   matched up.
2. **Vision** (`dualcam/vision`): a detector finds the cube in each frame, and a reader reads the colours of the
   faces it can see.
3. **Decode** (`dualcam/decode`): a beam search finds the sequence of moves that best explains the readings from both
   cameras. It starts from the scramble and ends at a solved cube.
4. **Analysis** (`dualcam/analysis`): splits the moves into CFOP steps, names the OLL and PLL cases, and works out the
   statistics and advice.
5. **UI** (`dualcam/ui`): a FastAPI server with the web pages.

## Tests

```bash
uv run pytest
```

## Credits

The cube detector and reader models, and parts of the decoding logic, come from
[cubevision](https://github.com/10FX/cubevision) under the Apache License 2.0. See [NOTICE](NOTICE).
