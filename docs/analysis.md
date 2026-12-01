# How the analysis is measured

## Frames needed (2026-12-01)

Session `20261201-161604` (scramble + solve, both cameras), decoded from the same readings with fewer frames:

| Frames used | Scramble part | Solve part |
|---|---|---|
| every frame (30 fps) | exact (19 moves) | 69 moves, 79 % agree |
| every 2nd (15 fps) | exact | the same 69 moves, 79 % |
| every 3rd (10 fps) | exact | the same 69 moves, 80 % |

So timed solves are read at 15 fps (every 2nd frame) during the solve, and a frame in four before it. One solve
only (its fastest part, the last layer, ran at 7–9 TPS): re-check with faster solves. Evaluation (`dualcam eval`)
still reads every frame.

## Pauses

The cameras' motion does not separate pauses from turning (hands keep moving while the cuber looks: motion in
1.7–2.1 s "slow starts" was 0.031–0.037, the solve's median 0.041). Pauses are gaps of ≥ 0.5 s between decoded
turns inside a step; the gap before a step's first turn is its recognition ("look"), counted apart.

## Targets used by the coach

Rough, from published guidance: cross ≤ 8 moves, F2L ≈ 30, a full CFOP solve ≈ 55–60 moves (Wikipedia
"Speedcuber"/"CFOP method"; community guides). Pause and recognition thresholds are the coach's own choices
(`dualcam/analysis/coach.py`).
