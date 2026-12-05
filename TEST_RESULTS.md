# TEST_RESULTS — Undervisited Radar R3

Build: re-authored from the design prose in a fresh session under
recording R3 (5 Dec 2026). `main.py` 948 lines, sha256
`0971bde0fe69369ac107eedf8bd8bd56954242affd3856e92f704a7c01d20a8a`.
`weights.json` sha256
`4d1e49cb7398a422e61a51a616006e8a53eae51febcebbb8543252b1fe3555aa`.
Hyperparameters shipped: l2=0.25, shrink_c=8.0, decay=0.10,
cap_rate=0.15, winsor_slope=0.20, winsor_accel=0.50.
Platt a=1.1013, b=−0.3034; sigma_launch=0.8709, sigma_est=0.4494,
weak_mult=1.0000. Class centres (S): none −15.80, quiet −5.86,
normal 8.91, viral 30.31; class_sigma=0.50.

## Official dev grade (kit grade-local, --driver process --worktree)

**76/100, 10/13 cases pass.** result_sha256
`3c1dbdbe6c9dd134ac2c05105a0799d6bbd313da5c17ef79fd0aa39f515562ce`.
L1 regrade reproduced byte for byte (deterministic). Compressed size
9,393.891 bytes.

| case | bar | score | result |
|------|-----|-------|--------|
| ex1  | 1.0 | 1.000 | pass — ranked exactly ["g114"] |
| p01 quiet  | 0.4 | 0.469 | pass |
| p02 quiet  | 0.4 | 0.531 | pass |
| p03 quiet  | 0.4 | 0.296 | FAIL |
| p04 normal | 0.4 | 0.303 | FAIL |
| p05 normal | 0.4 | 0.420 | pass |
| p06 normal | 0.4 | 0.342 | FAIL |
| p07 viral  | 0.4 | 0.518 | pass |
| p08 viral  | 0.4 | 0.681 | pass |
| p09 viral  | 0.4 | 0.570 | pass |
| p10 none   | 1.0 | 1.000 | pass (empty list) |
| p11 none   | 1.0 | 1.000 | pass (empty list) |
| p12 none   | 1.0 | 1.000 | pass (empty list) |

## Leave-one-week-out (fully nested, honest)

Hyperparameters selected per outer fold from the 11 inner weeks only;
calibration from inner-OOF; no leakage from the test week.

- CV-selected hyperparameters: mean 0.573, 10/12 @0.4, 12/12 @0.2,
  3/12 @0.6.
- Shipped hyperparameters (l2=0.25, shrink_c=8.0): mean 0.590, 10/12
  @0.4, 12/12 @0.2, 3/12 @0.6
  (p01 0.469, p02 0.531, p03 0.296, p04 0.410, p05 0.420, p06 0.393,
   p07 0.536, p08 0.583, p09 0.445, p10–p12 1.000).
- Week classification LOOWO: 12/12.

## In-sample (shipped weights, all 12 weeks)

Mean 0.594, 9/12 @0.4 (p03 0.296, p04 0.303, p06 0.342 fail).
ex1 exactly ["g114"].

## Kit check

`makefun check --worktree`: 5 passed, 0 failed, 16 skipped,
5 submission-phase (repository must be public and owned at submit time).

## Experiments run (all by nested LOOWO, official score)

- (l2, shrink_c) grid: flat 0.56–0.59; shipped (0.25, 8.0) best mean.
- (cap_rate, winsor_slope) grid: flat at cap 0.12–0.25 + winsor
  0.20–0.25 (0.58–0.59); winsor=999 (none) collapses to 0.27–0.40.
- Feature subsets: ALL46 0.590; LEAN25 0.502; MIN13 0.420.
- Target clipped at ln 100000: 0.564 (p03 0.0) — rejected.
- Drop slope7: 0.545; drop slope14: 0.475; drop both: 0.485 — rejected.
  The negative slope7 coefficient is a real deceleration signal, not a bug.
- S-formula variants (LOOWO classification): 100*(r50+e50)+100*mlc
  12/12; the 25-weight version 11/12 (p10 misclassified as quiet).

## Runtime

~0.13–0.26 s per case (cap 2 s), 1 CPU, no network. Deterministic:
grade-local L1 regrade byte-identical.

## Known failures

- p03 (0.296): false #1 pick (g45397) and a true breakout at rank 8
  (g81621, high visits, flat slope, decent staying power).
- p04 (0.303) / p06 (0.342): flat-riser breakouts invisible in the
  snapshot (p04 g11256 rank 119, p06 g43886 rank 45); even oracle-k
  cannot pass these weeks (0.367 / 0.388), so the ranking — not the
  list-length policy — is the binding constraint.
