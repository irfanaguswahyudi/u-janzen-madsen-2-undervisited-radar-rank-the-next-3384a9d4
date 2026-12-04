# Undervisited Radar — Rank the Next Roblox Breakout

Entry for make.fun bounty `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, 15 paid places). Offline Python 3.13 program, pure standard library.

## What it does

Reads one snapshot `/input/<id>.in` (games with 14 days of daily visits) and
writes `/output/<id>.out` = `{"ranked": [...]}` — the eligible games
(< 25,000 visits) most likely to pass 100,000 visits in the next 30 days,
likeliest first, at most 10 picks (empty list when the week looks breakout-free).

## Method

Ridge regression (l2=0.5, shrink_c=4) on log(visits after 30 days), fitted
offline on the 12 public practice snapshots, 46 features:

- per-game: recent level/growth/acceleration/spike, favorites + session-length
  staying power, age, 30-day projection (trend-fit level at the last
  positive day, projection clock starting at that day so trailing zeros
  decay the state, window-support-shrunk log-slope with pre-release zeros
  masked, grow / signed-trend / plateau / decay scenarios, dead-state
  fading with no grow/plateau revival and the trend rate clamped to decay
  for dead games), post-peak terms, trailing-zero /
  last-positive / pre-launch-zero terms, launch-age flags (age 0 included),
  second-half-minus-first-half log slope (`accel_slope`);
- per-week: cohort-consistent platform drift (mean per-game log change over
  comparable post-release intervals, pre-release zeros masked, changes
  with <2 post-release observations excluded, drift gated on ≥4
  post-release observations), median/90th-
  percentile growth of eligible and established games (group medians shrunk
  by group size), share of growers, median log-change and its spread.
- `P(breakout)` = sigmoid(Platt `a·z + b`) over `z = (prediction −
  ln 100000) / sigma_group`; sigma smoothed at nnz=5, inflated ×1.025 for
  weak recent support, and Platt (a, b) fitted on out-of-fold predictions
  (launch sigma 0.861, established 0.377). Ranking orders by the calibrated
  logit, not the saturating sigmoid. The count model (Poisson-binomial +
  conditional Bernoulli) works on the calibrated LOGITS in log-space, so
  extreme logits keep their relative weight.
- Week strength classifies the week (none/quiet/normal/viral, Gaussian
  likelihood, hidden-composition prior 2:6:3:6) → distribution over the
  number of breakouts, combined with the Poisson-binomial count distribution
  of the candidate logits via tuned logarithmic pooling plus a small
  uniform fallback mixture, with the prior censored at the cap = min(18,
  #candidates) (mass above the cap piles onto it — 10 is only the max
  picks and the score-denominator truncation) → list length k (0–10)
  maximising the mean pass-probability over the official bars 0.2/0.4/0.6,
  under a joint model in which hit probabilities and the breakout count
  are consistent.

Validation (fully nested leave-one-week-out, hyperparameters selected per
fold on inner weeks only): 12/12 pass at bar 0.4, 7/12 at bar 0.6, mean
0.688; synthetic-week validation (51 weeks, hidden composition): mean
0.680; grade-local 100/100 (13/13). See TEST_RESULTS.md for per-case
scores, exact binomial bounds, and the oracle decomposition.

Deterministic (no randomness), ~0.13 s per case at the maximum 340-game
cohort (cap 2 s), no network.

## Files

- `main.py` — the entry (pure stdlib).
- `weights.json` — fitted ridge weights (intercept, coef, mu, sd, sigma, week
  centres, N distributions, projection constants). Data file, read by main.py.
- `CHECKLIST.md` — bounty facts, locked design, validation, status.
- `TEST_RESULTS.md` — grade-local scores per case.
- `LICENSE` — MIT.

## Quick test

```bash
# from the unpacked kit directory:
node cli/makefun.mjs grade-local --kit . --bot <this repo> --driver process --worktree
```

Or per case, with the kit's checker:

```bash
cp <kit>/examples/input/p01.in /input/p01.in
python3 main.py            # writes /output/p01.out
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/input/p01.in <kit>/examples/reference/p01.out /output/p01.out
```
