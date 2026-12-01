# Cube Academy algorithms (the ones the cuber uses)

Read from https://cube.academy/pll-algs and https://cube.academy/oll-algs on 2026-12-01. For Milestone 5 (OLL/PLL
case names) and as known-good algs in tests.

**Status**
- PLL page: all 21 algs read. The page text does not tie each alg to its name (algs come *before* their headings)
  and long algs come split over two lines. **Names below were settled by simulation**: each alg solves exactly the
  case of one standard published alg (tests/test_cases.py), and the 21 are 21 different cases. Page order had four
  wrong (its "E" is Aa, its second "E" is Ab, its "Aa" is E) and six unnamed (F, Ra, Rb, Ja, Jb).
- OLL page: only cases up to the "C shapes" section came through (about 25 of 57); the rest was cut off. No OLL
  numbers on the page (only image file names).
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

## OLL (partial: first ~25 cases)

| Site group (image) | Alg |
|---|---|
| Solved cross (Sune) | R U R' U (R U2 R') |
| Solved cross (Anti-Sune) | (R U2 R') U' R U' R' |
| Solved cross (cross) | R U R' U (R U' R' U) R U2 R' |
| Solved cross (cross 2) | R U2 (R2 U') (R2 U') R2 U2 R |
| Solved cross (oll 05) | (R U R) D (R' U' R) D' R2 |
| Solved cross (oll 06) | R2 D' (R U' R') D (R U R) |
| Solved cross (headlights) | R2 D (R' U2 R) D' (R' U2 R') |
| T shapes | F (R U R' U') F' |
| T shapes | (R U R' U') (R' F R F') |
| Block shapes | (r U2 R') U' R U' r' |
| Block shapes | (r' U2 R) U R' U r |
| Edges only | (r U R' U') M (U R U' R') |
| Edges only | (R U R' U') M' (U R U' r') |
| Lightning | r U R' U (R U2 r') |
| Lightning | R' F' (r U' r') F2 R |
| Lightning | r' (R2 U R' U R U2 R') U M' |
| Lightning | r (R2 U' R U' R' U2 R) U' M |
| Lightning | (f R' F' R) (U R U' R') S' |
| Lightning | f' (r U r' U') (r' F r S) |
| P shapes | F (U R U' R') F' |
| P shapes | R' (U' F' U F) R |
| P shapes | R' U' F (U R U' R') F' R |
| P shapes | S (R U R' U') (R' F R f') |
| C shapes | R' U' (R' F R F') U R |
| C shapes | f R f' U' r' U' R U M' |
