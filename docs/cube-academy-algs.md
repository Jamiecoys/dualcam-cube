# Cube Academy algorithms (the ones the cuber uses)

Read from https://cube.academy/pll-algs and https://cube.academy/oll-algs on 2026-12-01. For Milestone 5 (OLL/PLL
case names) and as known-good algs in tests.

**Status**
- PLL page: all 21 algs read. The page text does not tie each alg to its name (algs come *before* their headings)
  and long algs come split over two lines. **Names below were settled by simulation**: each alg solves exactly the
  case of one standard published alg (tests/test_cases.py), and the 21 are 21 different cases. Page order had four
  wrong (its "E" is Aa, its second "E" is Ab, its "Aa" is E) and six unnamed (F, Ra, Rb, Ja, Jb).
- OLL page: all 57 read (in Chrome; a plain page reader got only the first ~25). No OLL numbers on the page.
- No 2-look pages found.
- Notation: the site writes `R3` (= `R'`) in Ub; the parser accepts it.

## PLL (named by simulation)

| Name | Alg |
|---|---|
| Ua | (R U R' U) R' U' (R2 U' R') U R' U R |
| Ub | R' U R' U' (R3 U') R' U (R U R2) |
| H | M2 U' (M2 U2 M2) U' M2 |
| Z | M' U' (M2 U') (M2 U') M' U2 M2 |
| Aa | x (R' U R') D2 (R U' R') D2 R2 x' |
| Ab | x R2 D2 (R U R') D2 (R U' R) x' |
| E | x' (R U' R') D (R U R') D' (R U R') D (R U' R') D' x |
| T | (R U R' U') R' F (R2 U' R') U' (R U R' F') |
| F | R' U' F' (R U R' U') R' F (R2 U' R') U' (R U R') U R |
| Ra | (R U' R' U') R U R D (R' U' R D') R' U2 R' |
| Rb | (R' U2 R U2) R' F (R U R' U') R' F' R2 |
| Ja | x R2 (F R F' R) U2 (r' U r) U2 x' |
| Jb | R U R' F' (R U R' U') R' F (R2 U' R') |
| Y | F (R U' R' U') R U R' F' (R U R' U') R' F R F' |
| Na | (R U R' U) R U R' F' (R U R' U') R' F (R2 U' R') U2 R U' R' |
| Nb | (R' U R U') R' (F' U' F) R U (R' U' R U') f R f' |
| V | (R' U R' U') R D' R' D R' U D' R2 U' R2 D R2 |
| Ga | R2 (U R' U R') U' R U' R2 (D U') R' U R D' |
| Gb | D R' U' R (U D') R2 U R' U (R U' R U') R2 |
| Gc | D R2 (U' R U' R) U R' U R2 (D' U) R U' R' |
| Gd | R U R' (U' D) R2 U' R U' (R' U R' U) R2 D' |

Note: the adjacent-swap section came as 8 lines: lines 1+2 joined are the T perm, lines 3+4 joined the F perm.

## OLL (all 57)

Read in Chrome on 2026-12-01 (the page reader had been cut off). Named by the site's group and position in it;
the site gives no OLL numbers. Checked: each moves only the last layer, and the 57 are 57 different cases.

| Name | Alg |
|---|---|
| Solved Cross 1 (Sune) | R U R' U (R U2 R') |
| Solved Cross 2 (Anti-Sune) | (R U2 R') U' R U' R' |
| Solved Cross 3 (H) | R U R' U (R U' R' U) R U2 R' |
| Solved Cross 4 (Pi) | R U2 (R2 U') (R2 U') R2 U2 R |
| Solved Cross 5 | (R U R) D (R' U' R) D' R2 |
| Solved Cross 6 | R2 D' (R U' R') D (R U R) |
| Solved Cross 7 (Headlights) | R2 D (R' U2 R) D' (R' U2 R') |
| T 1 | F (R U R' U') F' |
| T 2 | (R U R' U') (R' F R F') |
| Block 1 | (r U2 R') U' R U' r' |
| Block 2 | (r' U2 R) U R' U r |
| Edges Only 1 | (r U R' U') M (U R U' R') |
| Edges Only 2 | (R U R' U') M' (U R U' r') |
| Lightning 1 | r U R' U (R U2 r') |
| Lightning 2 | R' F' (r U' r') F2 R |
| Lightning 3 | r' (R2 U R' U R U2 R') U M' |
| Lightning 4 | r (R2 U' R U' R' U2 R) U' M |
| Lightning 5 | (f R' F' R) (U R U' R') S' |
| Lightning 6 | f' (r U r' U') (r' F r S) |
| P 1 | F (U R U' R') F' |
| P 2 | R' (U' F' U F) R |
| P 3 | R' U' F (U R U' R') F' R |
| P 4 | S (R U R' U') (R' F R f') |
| C 1 | R' U' (R' F R F') U R |
| C 2 | f R f' U' r' U' R U M' |
| Fish 1 | (F R' F' R) (U R U' R') |
| Fish 2 | R U2 R2’ (F R F' R) U2 R' |
| Fish 3 | (R U R' U') R' F (R2 U R' U') F' |
| Fish 4 | R U R' U (R' F R F') R U2 R' |
| W 1 | (R U R' U) R U' R' U' (R' F R F') |
| W 2 | (L' U' L U') L' U L U (r U’ r’ F) |
| Hook 1 | F (R U R' U') (R U R' U') F' |
| Hook 2 | (F R' F' R) U2 (R U' R' U) R U2 R' |
| Hook 3 | r U R' U (R U' R' U) R U2 r' |
| Hook 4 | r' U' R U' (R' U R U') R' U2 r |
| Hook 5 | r U' (r2’ U) (r2 U) r2’ U' r |
| Hook 6 | r' U (r2 U') (r2’ U') r2 U r' |
| Line 1 | F (U R U' R') (U R U' R') F' |
| Line 2 | R' (F' U' F U') R U R' U R |
| Line 3 | r U r' (U R U' R') (U R U' R') r U' r' |
| Line 4 | R' F (R U R U') R2 F' R2 U' R' U (R U R') |
| L 1 | r U r' (R U R' U') r U' r' |
| L 2 | R' F' R (L' U' L U) R' F R |
| L 3 | (F U R U') R2 F' R (U R U' R') |
| L 4 | R' F (R U R') F' R (F U' F') |
| Awkward 1 | r2 D' (r U r') D r2 U' (r' U' r) |
| Awkward 2 | F U (R U2 R' U') (R U2 R' U') F' |
| Awkward 3 | (R U R' U R U2 R') F (R U R' U') F' |
| Awkward 4 | R' U' F2 u' (R U R') D R2 B |
| Dot 1 | R U2 (R2 F R F') U2 (R' F R F') |
| Dot 2 | f (U R U' R') S' (U R U' R') F' |
| Dot 3 | (F R' F' R) U S' (R U' R') S |
| Dot 4 | S' (R U R') S U' (R' F R F') |
| Dot 5 | (r U R' U R U2 r’) (r’ U' R U' R' U2 r) |
| Dot 6 | (R' F2 R2 U2 R') F’ (R U2 R2 F2 R) |
| Dot 7 | S R' U' (R U) (R U) R U' R' S' |
| Dot 8 | (R' F2 R2 U2 R') F (R U2 R2 F2 R) |
