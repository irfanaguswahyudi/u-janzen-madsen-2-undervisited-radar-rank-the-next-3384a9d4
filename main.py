#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot /input/<id>.in, writes /output/<id>.out = {"ranked": [...]}.

Method (fitted offline on the 12 public practice snapshots, ridge on
log(visits after 30 days), 46 features):
  * per-game features: recent level/growth/acceleration/spike, favorites and
    session-length staying power, age, 30-day projection (trend-fit level at
    the last positive day, shrunk log-slope, grow/signed-trend/plateau/decay
    scenarios, with the projection clock starting at the last positive day
    so trailing zeros decay the current state), post-peak terms,
    trailing-zero / last-positive / pre-launch-zero terms, launch-age flags,
    and a slope-acceleration term (last-7 log slope minus first-7 log
    slope, 0.0 when either half is unestimable -- an unmeasured slope
    is not a zero slope, so a 3-day-old game growing steadily does not
    get a phantom +0.5 acceleration). Pre-release zeros are masked out
    of every trend/drift estimate (they are structural, not
    observations); zeros after release are kept wherever the
    estimator can take them (log1p slopes, half-log-change means,
    projection slopes, week aggregates); the per-game log slopes
    (log_rate, rate7) are positive-only by definition, and the
    zeros-kept per-game trend is the separate slope_log1p feature.
    Zero-to-positive transition terms (a last-day
    jump from zero, a revival flag, recent-vs-full slope difference, and
    recovery from the recent minimum) were built and screened by LOOWO in
    R5 and NOT adopted: they did not improve the official score (the
    jump term hurt it: p02 0.469 -> 0.296 in the screening LOOWO), so
    they are not in the shipped feature set; see TEST_RESULTS.md.
  * week features: cohort-consistent platform drift (mean per-game log
    change over comparable post-release intervals, pre-release zeros
    masked, only games with >= 4 post-release observations included),
    median/90th percentile log1p growth of eligible and established
    games (post-release zeros KEPT: a week whose games all died reads
    as dead, not as growing -- a positive-only slope would report
    ln 2 for [1,2,4,8,16,32,64,0,0,0,0,0,0,0] and classify the week
    viral), share of growers, median log-change and its spread (group
    medians shrunk toward the overall median by group size, where the
    group size is the number of games with an ESTIMABLE change, not
    the number of games in the group). A game's
    half-log-change enters a week median only when its post-release
    series is long enough to estimate one (at least 2 days); the share
    of games with an estimable change was screened as a week feature in
    R5 and not adopted (nearly constant across weeks, ~0.98). Per-game
    log slopes enter the week aggregates only when estimable (>= 3
    post-release days); an unmeasured slope is not a zero slope.
  * P(breakout) = sigmoid(Platt a*z + b) over z=(ridge prediction -
    ln 100000) / sigma_group, sigma smoothed at nnz=5 and inflated for
    weak recent support (few positive days in the last 7, or trailing
    zeros), Platt (a, b) fitted on out-of-fold predictions.
  * Week strength S classifies the week (none/quiet/normal/viral) with a
    Gaussian likelihood and the known hidden composition prior
    (2:6:3:6) -> a distribution over the number of breakouts N, combined
    with the Poisson-binomial count distribution implied by the candidate
    probabilities via a tuned logarithmic pooling (geometric blend,
    weights["count_cfg"]) whose fallback is a small uniform mixture, never
    an additive floor. This pooling is a tuned combination, not a Bayesian
    update on independent evidence: the class prior and the candidate
    probabilities both read the same week. The pooling itself runs
    entirely in log space (log class-prior mix + log Poisson-binomial,
    normalised by log-sum-exp): a float product of two ~1e-200 factors
    underflows to 0.0 and would silently switch the model to the PB
    fallback, so no probability is ever multiplied in float.
  * The list length k (0..10, 0 = empty list) maximises the mean
    pass-probability over the official bars 0.2/0.4/0.6, computed from a
    joint model: conditional on N=n, breakout sets follow the conditional
    Bernoulli distribution of the candidate odds, so hit probabilities and
    the count are consistent (no double-counting of week evidence).
    The count model works on the CALIBRATED LOGITS throughout (never on
    clipped sigmoids): the Poisson-binomial and the conditional-Bernoulli
    pattern probabilities are computed from log-odds with elementary
    symmetric sums in log-space, so two candidates with logits 50 and
    40 keep their true conditional odds (0.999955, not 0.5) instead of
    both saturating to p = 1. The count N is the ACTUAL number of
    breakouts among the candidates (up to min(18, #candidates)); the
    score denominator alone truncates at 10. The class prior is
    censored at n_cap = min(18, #candidates): prior mass above the
    candidate count piles onto the cap, because there cannot be more
    breakouts than candidates.
  * Ranking orders by the calibrated logit (not the saturated sigmoid),
    so extreme predictions keep their order; the id is only a tie-break.
    The blend variant (when selected) ranks by the mean logit and its
    probability is the sigmoid of that same mean logit, so ranking and
    count agree; ridge (shipped) and logistic are consistent by the
    same rule.
  * A game classified dead (>= 3 trailing zeros with a non-positive
    OBSERVATIONAL 7-day slope, or >= 5 trailing zeros) never projects
    growth: its trend scenario decays at least at -decay, and it gets
    no grow / plateau weight. The dead gate uses the slope BEFORE
    shrinkage to the week prior: a spike-then-zero game
    ([0,0,0,100,0,0,0]) has observational slope 0 but a positive
    shrunk rate from the prior, and must still be dead.

Pure standard library, deterministic, no network, no randomness.
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET_LOG = math.log(100000.0)
ELIGIBLE_MAX = 25000
MAX_PICKS = 10
N_MAX = 18

# Rank weights 1/log2(i+2) for i = 0..9.
W = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
# PATTERN_SUMS[mask][k] = sum of W[i] for i < k with bit i of mask set
# (mask ranges over hit patterns of the top-10 picks).
PATTERN_SUMS = []
for _mask in range(1 << MAX_PICKS):
    _row = [0.0]
    for _k in range(1, MAX_PICKS + 1):
        _row.append(_row[-1] + (W[_k - 1] if (_mask >> (_k - 1)) & 1 else 0.0))
    PATTERN_SUMS.append(_row)


def _mean(xs):
    return statistics.mean(xs) if xs else 0.0


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _percentile(xs, p):
    """Linear-interpolation percentile, matching numpy's default method."""
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    if n == 1:
        return s[0]
    pos = (p / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    frac = pos - lo
    if lo + 1 >= n:
        return s[lo]
    return s[lo] * (1.0 - frac) + s[lo + 1] * frac


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _logaddexp(a, b):
    """log(exp(a) + exp(b)), stable for -inf and large magnitudes."""
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _logsumexp(logs):
    """log(sum(exp(x))) over a list, stable; -inf when all are -inf."""
    if not logs:
        return float("-inf")
    m = max(logs)
    if m == float("-inf"):
        return float("-inf")
    return m + math.log(sum(math.exp(v - m) for v in logs
                            if v != float("-inf")))


def _log_elem_symmetric(log_odds, n_max):
    """log of the elementary symmetric sums e[0..n_max] of exp(log_odds).

    Computed by DP in log-space (logaddexp), so odds of e.g. exp(50)
    never overflow and tiny odds never underflow to zero. e[n] is the
    sum over all n-subsets of the product of their odds.
    """
    loge = [float("-inf")] * (n_max + 1)
    loge[0] = 0.0
    n = 0
    for lo in log_odds:
        n += 1
        hi = min(n_max, n)
        for j in range(hi, 0, -1):
            loge[j] = _logaddexp(loge[j], loge[j - 1] + lo)
    return loge


def _log1m_sigmoid(l):
    """log(1 - sigmoid(l)) = -softplus(l), computed stably."""
    if l >= 0:
        return -l - math.log1p(math.exp(-l))
    return -math.log1p(math.exp(l))


def _ols_slope(pts):
    """Slope of y on x for [(x, y), ...]; 0.0 when degenerate."""
    n = len(pts)
    if n < 2:
        return 0.0
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if not den:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _ols_fit(pts):
    """(slope, intercept) of y on x; (0.0, mean y) when degenerate."""
    n = len(pts)
    if n == 0:
        return 0.0, 0.0
    if n < 2:
        return 0.0, sum(p[1] for p in pts) / n
    slope = _ols_slope(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    return slope, my - slope * mx


def log_slope_or_none(dv, window=14):
    """OLS slope of log(daily visits) over the last `window` days (v > 0).

    Returns None when the slope is UNESTIMABLE (< 3 positive points):
    callers that aggregate (week medians) must EXCLUDE such games
    instead of treating the unmeasured slope as 0.0, or a week full of
    brand-new games would look flat for lack of data. Callers that
    need a per-game number (game features) map None to 0.0 via
    log_slope() below.
    """
    pts = [(t, math.log(v)) for t, v in enumerate(dv[-window:]) if v > 0]
    if len(pts) < 3:
        return None
    return _ols_slope(pts)


def log_slope(dv, window=14):
    """OLS slope of log(daily visits) over the last `window` days (v > 0)."""
    s = log_slope_or_none(dv, window)
    return s if s is not None else 0.0


def log1p_slope_or_none(dv, age=0, window=14):
    """OLS slope of log1p(daily visits) over post-release days.

    Unlike log_slope_or_none (positive points only), post-release
    ZEROS are observations here: a game whose activity stopped must
    drag the slope down instead of vanishing from it. A week of
    [1,2,4,8,16,32,64,0,0,0,0,0,0,0] games has a positive-only slope
    of ln 2 and reads as viral; its log1p slope is about -0.18 and
    the week reads as dead (see the unit test). Pre-release days are
    masked (structural zeros). Returns None when fewer than 3
    post-release days are in the window: an unmeasured slope is not
    a zero slope.
    """
    n = len(dv)
    start = _post_release_start(dv, age)
    lo = max(start, n - window)
    pts = [(t, math.log1p(v)) for t, v in enumerate(dv) if t >= lo]
    if len(pts) < 3:
        return None
    return _ols_slope(pts)


def _res_std(dv):
    """Population std of residuals of log(v) regressed on day index."""
    pts = [(t, math.log(v)) for t, v in enumerate(dv) if v > 0]
    if len(pts) < 4:
        return 0.0
    slope, icept = _ols_fit(pts)
    resid = [p[1] - (slope * p[0] + icept) for p in pts]
    m = sum(resid) / len(resid)
    return math.sqrt(sum((r - m) ** 2 for r in resid) / len(resid))


def _post_release_start(dv, age):
    """First absolute index that is at or after release.

    The snapshot's 14 daily counts are the 14 days before the snapshot,
    oldest first; a game released `age` days before the snapshot has its
    last `age` days post-release (release day = snapshot_date - age).
    Age 0 therefore means NO post-release day in the series (start == n),
    which is consistent with prelaunch_zeros counting the whole series
    as pre-release at age 0 -- the old `if age > 0 else 0` branch instead
    treated the whole series as post-release at age 0. The contract
    (RULES.txt) guarantees age >= 1, so this is defensive only, but the
    rule must be the same in every masking site.
    """
    return max(0, len(dv) - age)


def _post_release_len(dv, age):
    """Number of days at or after release in the series."""
    return len(dv) - _post_release_start(dv, age)


def _half_log_change(dv, age=0):
    """log((mean 2nd half + 1) / (mean 1st half + 1)) of the POST-RELEASE series.

    Pre-release zeros are structural (the game did not exist yet), so only
    days at or after release (absolute index >= len(dv) - age) enter the
    means. Zeros AFTER release stay in the means: they are observed.

    Returns None when the post-release series is too short to estimate a
    change (< 2 days): callers that aggregate (week medians/drift) must
    EXCLUDE such games instead of treating the unmeasured change as 0.0,
    or a week full of brand-new games would look flat. Callers that need
    a per-game number (game_feats growth7) map None to 0.0 themselves.

    NOTE (R4/R5, tested twice): a per-day version (dividing by the gap
    between the half-centres so 7-day and 14-day series report the same
    rate) was tried and REJECTED on evidence both times: R4 found it
    broke the ex1 exact-match contract with no practice-week gain, and
    R5 re-tested it with a FULL refit + fully nested LOOWO, where it
    lost outright (nested mean 0.664 vs 0.686, 11/12 vs 12/12 @0.4)
    even though ex1 passed that time. The horizon-mixing concern is
    real but small on contract data (14-day histories; 7-day games
    are new launches whose drift is a minor input), and the total
    form is what the ex1 contract validates. Pre-release masking (the
    concrete contamination bug in this function) is kept.
    """
    n = len(dv)
    if n < 2:
        return None
    start = _post_release_start(dv, age)
    obs = dv[start:]
    m = len(obs)
    if m < 2:
        return None
    h = m // 2
    return math.log((_mean(obs[h:]) + 1.0) / (_mean(obs[:h]) + 1.0))


def game_feats(g):
    dv = g.get("daily_visits") or []
    n = len(dv)
    visits = g.get("visits") or 0
    age = g.get("days_since_release") or 0
    mean = _mean(dv)
    last3 = _mean(dv[-3:]) if n >= 3 else mean
    # prev4: mean of the [-7:-3] window restricted to POST-RELEASE days.
    # A flat game released 3 days ago has that window entirely before
    # release (zeros), which made accel look like a launch ramp under
    # the old code; with no post-release day in the window the
    # acceleration is unmeasured and accel is 0.0 (computed below).
    if n >= 7:
        prev_vals = [dv[i] for i in range(n - 7, n - 3)
                     if i >= _post_release_start(dv, age)]
        prev4 = _mean(prev_vals) if prev_vals else None
    else:
        prev4 = mean
    r = log_slope(dv)
    r7 = log_slope(dv, 7)
    mx = max(dv) if dv else 0
    need = (100000 - visits) / 30.0
    fav = g.get("favorites", 0) / visits if visits else 0.0
    sess = g.get("avg_session_min") or 0.0
    stay = fav * 10.0 + sess / 10.0
    nnz = sum(1 for v in dv if v > 0)
    # Trailing zeros / last positive visit: post-peak death signal.
    trail_zeros = 0
    for v in reversed(dv):
        if v > 0:
            break
        trail_zeros += 1
    pos_idx = [i for i, v in enumerate(dv) if v > 0]
    active_span = (pos_idx[-1] - pos_idx[0] + 1) if pos_idx else 0
    # Leading zeros that are pre-launch (structural) vs post-release zeros.
    lead_zeros = 0
    for v in dv:
        if v > 0:
            break
        lead_zeros += 1
    prelaunch_zeros = float(min(lead_zeros, max(0, n - age))) if n else 0.0
    # Slope on log1p over post-release days: zeros after release kept.
    start = _post_release_start(dv, age)
    pts_lp = [(t, math.log1p(v)) for t, v in enumerate(dv) if t >= start]
    slope_log1p = _ols_slope(pts_lp) if len(pts_lp) >= 3 else 0.0
    # Slope acceleration (last-7 log slope minus first-7 log slope):
    # the one trajectory-consistency term that survived LOOWO screening
    # in R5 (dropping it loses ~0.002 mean and one @0.6 pass). The other
    # R5 candidates (zjump, revive7, slope_diff, dip_rec) were screened
    # the same way and not adopted; see TEST_RESULTS.md. A half whose
    # slope is UNESTIMABLE (< 3 positive points) is missing, not zero:
    # a 3-day-old game growing steadily ([0]*11+[25,50,100]) has a
    # last-7 slope of ln 2 and no first-7 slope at all, so the old
    # code reported a phantom +0.5 acceleration for constant
    # exponential growth. accel_slope is 0.0 then. (An
    # accel_slope_ok support indicator was tested as a separate
    # candidate in R7 and carried no signal -- zeroing it changed
    # LOOWO by exactly 0.0000 -- so it is not a model input.)
    _s_last = log_slope_or_none(dv[-7:], 7)
    _s_first = log_slope_or_none(dv[:7], 7)
    if _s_last is not None and _s_first is not None:
        accel_slope = _clip(_s_last - _s_first, -0.5, 0.5)
    else:
        accel_slope = 0.0
    hlc = _half_log_change(dv, age)
    f = {}
    f["log_last3"] = math.log1p(last3)
    f["log_rate"] = _clip(r, -0.5, 0.6)
    f["rate7"] = _clip(r7, -0.5, 0.6)
    f["growth7"] = hlc if hlc is not None else 0.0
    f["accel"] = math.log((last3 + 1) / (prev4 + 1)) if prev4 is not None else 0.0
    f["spike_ratio"] = math.log((mx + 1) / (last3 + 1))
    f["jump"] = math.log((dv[-1] + 1) / (dv[-2] + 1)) if n >= 2 and dv[-2] > 0 else 0.0
    f["accel_slope"] = accel_slope
    f["fav"] = fav
    f["sess"] = sess
    f["log_age"] = math.log1p(age)
    f["nnz"] = float(nnz)
    f["log_need_ratio"] = math.log((need + 1) / (last3 + 1))
    f["res_std"] = _res_std(dv)
    f["log_visits"] = math.log1p(visits)
    f["last3_vs_mean"] = math.log((last3 + 1) / (mean + 1))
    f["rate_x_stay"] = f["log_rate"] * stay
    f["last3_x_stay"] = f["log_last3"] * stay
    # NOTE: `stay` itself and `last_vs_prev` (a duplicate of `jump`) are
    # diagnostics only and are deliberately NOT returned: nothing in the
    # ranking path reads them, so they must not look like model inputs.
    f["log_last"] = math.log1p(dv[-1]) if dv else 0.0
    f["trail_zeros"] = float(trail_zeros)
    f["active_span"] = float(active_span)
    f["prelaunch_zeros"] = prelaunch_zeros
    f["slope_log1p"] = slope_log1p
    f["age_le4"] = 1.0 if 0 <= age <= 4 else 0.0
    f["age_le7"] = 1.0 if 0 <= age <= 7 else 0.0
    return f


def week_feats(games):
    elig = [g for g in games if (g.get("visits") or 0) < ELIGIBLE_MAX]
    est = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_MAX]
    # Cohort-consistent drift: mean per-game log change between the two
    # halves of each game's OWN observed series (comparable intervals),
    # over games with >= 4 POST-RELEASE observations (not 4 calendar
    # days: a 7-day-old game has only 7 post-release days, and a game
    # released yesterday has 1). Totals over mixed-length
    # histories are biased (a 7-day flat game adds 100/day to the first
    # half and 200/day to the second, reporting drift=1.0 for flat games);
    # per-game changes are not. Observed zeros count as observed; missing
    # days simply are not in the series.
    nd = 0
    for g in games:
        nd = max(nd, len(g.get("daily_visits") or []))
    drift_vals = []
    if games and nd:
        for g in games:
            dv_g = g.get("daily_visits") or []
            age_g = g.get("days_since_release") or 0
            if _post_release_len(dv_g, age_g) >= 4:
                v = _half_log_change(dv_g, age_g)
                if v is not None:
                    drift_vals.append(v)
        drift = _mean(drift_vals)
    else:
        drift = 0.0
    # Per-game log1p slopes enter the week aggregates ONLY when estimable
    # (>= 3 post-release days): an unmeasured slope is not a zero slope,
    # and it must not dilute the growers share either (the denominator
    # is the number of games with an estimable slope). The slope is on
    # log1p, NOT on log of positive points only: post-release zeros are
    # observations, so a game whose activity stopped drags its slope
    # down instead of vanishing from the median. (R6: a positive-only
    # slope reported ln 2 for [1,2,4,8,16,32,64,0,0,0,0,0,0,0] and a
    # week of such games read as viral with S ~ 64.8; the log1p slope
    # is about -0.18 and the week reads as dead.)
    rates = [v for v in (log1p_slope_or_none(
        g.get("daily_visits") or [], g.get("days_since_release") or 0)
        for g in elig) if v is not None]
    erates = [v for v in (log1p_slope_or_none(
        g.get("daily_visits") or [], g.get("days_since_release") or 0)
        for g in est) if v is not None]
    # Median per-game per-day log change (robust to one huge game) and
    # its spread. Pre-release zeros are masked inside _half_log_change.
    # A change enters the median ONLY when it is estimable (>= 2
    # post-release days): an unmeasured change is not a zero change.
    # chg_support is the share of games with an estimable change, so a
    # week of brand-new games does not look flat for lack of data.
    chg = []
    for g in games:
        v = _half_log_change(g.get("daily_visits") or [],
                             g.get("days_since_release") or 0)
        if v is not None:
            chg.append(v)
    echg = []
    for g in est:
        v = _half_log_change(g.get("daily_visits") or [],
                             g.get("days_since_release") or 0)
        if v is not None:
            echg.append(v)
    wk = {
        "drift": drift,
        "rate_p50": _median(rates),
        "rate_p90": _percentile(rates, 90),
        "est_p50": _median(erates),
        "growers": (sum(1 for r in rates if r > 0.05) / len(rates)) if rates else 0.0,
        "med_logchg": _median(chg),
        "est_med_logchg": _median(echg),
        "logchg_iqr": _percentile(chg, 75) - _percentile(chg, 25),
    }
    # Group-size shrinkage (pseudo-count 5): a median over few games is
    # pulled toward the overall median / rate, so a week with 2
    # established games cannot dominate S through est_med_logchg, and a
    # week with no growers cannot fall back to a hardcoded 0.08.
    # The weight is the number of games with an ESTIMABLE change
    # (len(echg)), not the size of the group (len(est)): a group whose
    # games have no estimable change contributes no evidence, so its
    # median falls back to the overall median instead of being shrunk
    # toward it with phantom weight. (R5 bug: n_est = len(est).)
    n_est_chg = len(echg)
    wk["est_med_logchg"] = ((n_est_chg * wk["est_med_logchg"]
                             + 5.0 * wk["med_logchg"]) / (n_est_chg + 5.0)
                            if n_est_chg else wk["med_logchg"])
    growers_rates = [r for r in rates if r > 0.05]
    n_grow = len(growers_rates)
    wk["grower_rate_med"] = ((n_grow * _median(growers_rates)
                              + 5.0 * wk["rate_p50"]) / (n_grow + 5.0)
                             if n_grow else wk["rate_p50"])
    return wk


def proj_total(g, wk, d0=5.0, d1=3.0, rcap=0.35, decay=0.10, shrink_c=4.0):
    """Projected total visits after 30 days under grow/trend/plateau/decay.

    Level at the last POSITIVE day comes from a trend fit over the last 7
    days (never extrapolated past the last observed positive day). The
    projection clock starts AT that last positive day: if h trailing zeros
    separate it from the snapshot, the first future day is h+1 days after
    the level, so a dying tail decays through the gap instead of keeping
    the old level as a full baseline. The log-slope is shrunk toward a
    week-state-conditioned prior (growers' median rate blended with the
    median eligible rate by the growers share, not growers alone);
    shrinkage strength uses only the support inside the 7-day window
    (positive points and the span they cover). Pre-release zeros are
    MASKED from the slope fit: only days at or after release enter it
    (a flat game released 3 days ago has slope 0, not ~0.33 from the
    [0,0,0,0,100,100,100] window); zeros after release stay in as
    observations. Scenarios: grow (rate floored at 0, never at +0.02 when
    the trend is negative), signed trend continuation (unbounded decay
    when r < 0, so a fading game keeps fading instead of freezing at a
    positive level), plateau, decay; the trend weight grows with a
    negative slope and with trailing zeros. A game classified dead
    (>= 3 trailing zeros with a non-positive OBSERVATIONAL 7-day slope
    r7, or >= 5 trailing zeros) gets no grow and no plateau weight at
    all, AND its trend scenario decays at least at -decay: the shrunk
    rate r can stay positive for a dead game (the week prior_rate
    pulls it up), so an unclamped trend scenario would revive it. A dead game's projection is trend/decay only, both
    decaying. Returns (projected_total, shrunk_rate, duration_days,
    decay_weight).
    """
    dv = g.get("daily_visits") or []
    visits = g.get("visits") or 0
    age = g.get("days_since_release") or 0
    fav = g.get("favorites", 0) / visits if visits else 0.0
    sess = g.get("avg_session_min") or 0.0
    stay = fav * 10.0 + sess / 10.0
    recent = dv[-7:]
    n = len(dv)
    n7 = len(recent)
    pos7 = [(t, v) for t, v in enumerate(recent) if v > 0]
    nnz7 = len(pos7)
    trail_zeros = 0
    for v in reversed(dv):
        if v > 0:
            break
        trail_zeros += 1
    # Slope over the last 7 days: log-slope on positive points; when the
    # window contains zeros, log1p slope over all 7 days so a dying tail
    # (zeros after activity) pulls the slope down instead of being ignored.
    # Days BEFORE release are masked: their zeros are structural, not a
    # flat-then-jump observation. (log_slope only uses v > 0, so the
    # positive-points branch needs no masking.)
    if n7 >= 3 and any(v == 0 for v in recent):
        start_abs = _post_release_start(dv, age)
        base = n - n7
        pts7 = [(t, math.log1p(v)) for t, v in enumerate(recent)
                if base + t >= start_abs]
        r7 = _ols_slope(pts7) if len(pts7) >= 3 else log_slope(dv, 7)
    else:
        r7 = log_slope(dv, 7)
    # Week-state-conditioned prior slope.
    growers = wk.get("growers", 0.5)
    prior_rate = _clip(growers * wk.get("grower_rate_med", 0.08)
                       + (1.0 - growers) * wk.get("rate_p50", 0.0),
                       -0.2, rcap)
    # Shrinkage from support INSIDE the 7-day window: a cluster of points
    # on 2 days is weak support even if the full history is long.
    if nnz7 >= 2:
        span7 = pos7[-1][0] - pos7[0][0]
        support = nnz7 * _clip(span7 / 6.0, 0.2, 1.0)
    elif nnz7 == 1:
        support = 0.2
    else:
        support = 0.0
    alpha = (support / (support + shrink_c)) if shrink_c > 0 else 1.0
    r = _clip(alpha * r7 + (1.0 - alpha) * prior_rate, -0.5, rcap)
    dur = _clip(d0 + d1 * stay, 1.0, 30.0)
    # Trend-fit level at the last POSITIVE day in the window.
    pts = [(t, math.log(v)) for t, v in pos7]
    if len(pts) >= 3:
        slope_t, icept = _ols_fit(pts)
        end_t = pos7[-1][0]
        level = math.exp(icept + slope_t * end_t)
    elif pos7:
        level = _mean([v for _, v in pos7[-3:]])
    else:
        level = 0.0
    if level <= 0:
        return float(visits), r, dur, 0.0
    mx = max(dv) if dv else 0
    last3 = _mean(dv[-3:]) if len(dv) >= 3 else (dv[-1] if dv else 0.0)
    post_peak = math.log((last3 + 1) / (mx + 1)) if mx > 0 else 0.0
    # h = days from the last positive day to the snapshot day. The future
    # day t is h+t days after the level, so trailing zeros decay (or, for
    # a growing game, advance) the state before the projection starts.
    h = (n7 - 1) - pos7[-1][0]

    def _scenario_total(rate, flat_after):
        tot = float(visits)
        for t in range(1, 31):
            if flat_after is None:
                tt = h + t
            else:
                tt = min(h + t, h + flat_after)
            tot += level * math.exp(rate * tt)
        return tot

    # Dead state: activity has stopped (trailing zeros + non-positive
    # OBSERVATIONAL trend, or a long zero tail). The gate uses r7, the
    # 7-day slope BEFORE shrinkage to the week prior: a spike-then-zero
    # game ([0,0,0,100,0,0,0]) has r7 == 0 but a positive shrunk rate
    # r from the prior, and must still be dead -- otherwise the prior
    # alone revives a game whose own series shows no activity. A
    # genuinely reviving game has r7 > 0 and is not dead. No grow /
    # plateau revival for a dead game, and the trend scenario itself
    # must decay: the trend rate is clamped to at most -decay (never a
    # flat or growing continuation of the last level).
    dead = (trail_zeros >= 3 and r7 <= 0) or trail_zeros >= 5
    trend_rate = min(r, -decay) if dead else r
    tot_grow = _scenario_total(max(r, 0.0), dur)
    # A negative trend keeps decaying past `dur` instead of freezing.
    tot_trend = _scenario_total(trend_rate, None) if trend_rate < 0 else _scenario_total(trend_rate, dur)
    tot_plat = _scenario_total(0.0, None)
    tot_decay = _scenario_total(-decay, None)
    decay_w = 0.15 + 0.45 * _clip(-post_peak / 2.0, 0.0, 1.0)
    trend_w = 0.05
    if r < 0:
        trend_w += 0.35 * _clip(-r / 0.3, 0.0, 1.0)
    trend_w += 0.15 * _clip(trail_zeros / 7.0, 0.0, 1.0)
    trend_w = min(trend_w, 0.6)
    if dead:
        grow_w = 0.0
        plat_w = 0.0
    else:
        grow_w = (0.10 + 0.55 * _clip(stay / 2.0, 0.0, 1.0)) if r > 0 else 0.0
        plat_w = max(0.05, 1.0 - decay_w - grow_w - trend_w)
    s = decay_w + grow_w + plat_w + trend_w
    decay_w, grow_w, plat_w, trend_w = decay_w / s, grow_w / s, plat_w / s, trend_w / s
    tot = (grow_w * tot_grow + trend_w * tot_trend + plat_w * tot_plat
           + decay_w * tot_decay)
    return tot, r, dur, decay_w


def extra_feats(g, wk, strength):
    dv = g.get("daily_visits") or []
    n = len(dv)
    mx = max(dv) if dv else 0
    last3 = _mean(dv[-3:]) if n >= 3 else (dv[-1] if dv else 0.0)
    visits = g.get("visits") or 0
    fav = g.get("favorites", 0) / visits if visits else 0.0
    sess = g.get("avg_session_min") or 0.0
    stay = fav * 10.0 + sess / 10.0
    r = log_slope(dv, 7)
    nnz = sum(1 for v in dv if v > 0)
    small = 1.0 if nnz <= 3 else 0.0
    e = {}
    e["last_over_max"] = math.log((dv[-1] + 1) / (mx + 1)) if mx > 0 else 0.0
    e["post_peak"] = math.log((last3 + 1) / (mx + 1)) if mx > 0 else 0.0
    e["rate_x_S"] = r * strength
    e["loglast3_x_S"] = math.log1p(last3) * strength / 10.0
    e["newlaunch_x_S"] = small * strength
    e["stay_x_S"] = stay * strength / 10.0
    e["flat_proj"] = math.log(max(visits + 30 * last3, 1) / 100000.0)
    e["nnz_small"] = small
    e["log_last_x_nnz"] = math.log1p(last3) * small
    return e


def week_strength(wk, s_med_w=25.0):
    """Robust week-strength index S.

    Median-based log change replaces the outlier-sensitive total drift;
    rate_p50 / est_p50 are already medians of per-game slopes.
    """
    return 100.0 * (wk["rate_p50"] + wk["est_p50"]) + s_med_w * wk["med_logchg"]


def class_logprobs(strength, centers, sigma, prior):
    """log P(week class | S): Gaussian log-likelihood + log prior.

    Normalised by log-sum-exp, so a class many sigmas away keeps a
    FINITE log-probability (about -28000 for a dead week under the
    viral centre) instead of underflowing to 0.0 in float -- the
    count pooling downstream works in log space and needs those
    values. class_probs() is this exponentiated.
    """
    logs = {}
    for c, cen in centers.items():
        z = (strength - cen) / sigma
        logs[c] = math.log(max(prior.get(c, 0.0), 1e-12)) - 0.5 * z * z
    norm = _logsumexp(list(logs.values()))
    return {c: v - norm for c, v in logs.items()}


def class_probs(strength, centers, sigma, prior):
    """P(week class | S): Gaussian likelihood x known hidden prior.

    Gaussian (not Laplace) tails, so P(none) -> 1 as S -> -inf and
    P(viral) -> 1 as S -> +inf. Stable softmax via max-subtraction.
    """
    logs = class_logprobs(strength, centers, sigma, prior)
    return {c: math.exp(v) for c, v in logs.items()}


def poisson_binomial_log(logits, n_max):
    """log P(sum Y = n) for n = 0..n_max, kept in log space.

    Same computation as poisson_binomial but without the final
    exponentiation: a probability like e^-3000 (300 near-certain
    candidates, P(N=0)) is 0.0 in float but a finite -3000.0 here,
    and the geometric pooling downstream needs that value -- with
    the float version the prior mass on N=0 would be multiplied by
    exactly 0.0 and lost.
    """
    if not logits:
        return [0.0] + [float("-inf")] * n_max
    loge = _log_elem_symmetric(logits, min(n_max, len(logits)))
    log1m = sum(_log1m_sigmoid(l) for l in logits)
    logs = []
    for n in range(n_max + 1):
        if n > len(logits) or loge[n] == float("-inf"):
            logs.append(float("-inf"))
        else:
            logs.append(loge[n] + log1m)
    return logs


def poisson_binomial(logits, n_max):
    """P(sum Y = n) for independent Bernoulli(sigmoid(l)), n = 0..n_max.

    Takes CALIBRATED LOGITS, not probabilities: the elementary symmetric
    sums are computed in log-space from the log-odds, so candidates with
    logits 50 and 40 keep their true odds instead of both saturating
    to p = 1.0 in binary64. log P(N=n) = log e_n + sum log(1-p_i),
    with log(1-p) = -softplus(l) computed stably.
    """
    logs = poisson_binomial_log(logits, n_max)
    top = max(logs)
    vals = [math.exp(v - top) if v > float("-inf") else 0.0 for v in logs]
    tot = sum(vals)
    return [v / tot for v in vals]


def _pattern_pass_probs(logits, n_dist):
    """For each k, P(score_k >= t) per threshold, under the joint model.

    Conditional on N=n, the breakout set follows the conditional Bernoulli
    distribution of the candidate odds, so P(Y_i=1 | N=n) sums to n and
    the count and the hits are consistent. Hit patterns of the top-10
    picks are enumerated (2^10); breakouts outside the top-10 enter only
    through the elementary symmetric sums of their odds. All odds work
    happens in log-space (see poisson_binomial): the pattern probability
    is exp(sum of in-pattern log-odds + log e_rest - log e_all), so
    extreme logits keep their relative weight instead of saturating.
    The score denominators are precomputed once per (k, n) instead of
    being re-summed inside the innermost loop.
    Returns (pass_probs, exp_scores): pass_probs[k] = {t: prob}, k = 0..10.
    """
    thresholds = (0.2, 0.4, 0.6)
    m = min(MAX_PICKS, len(logits))
    n_cap = min(N_MAX, len(logits))
    if m == 0:
        return ({0: {t: n_dist.get(0, 0.0) for t in thresholds}}, {0: n_dist.get(0, 0.0)})
    loge_all = _log_elem_symmetric(logits, n_cap)
    loge_rest = _log_elem_symmetric(logits[m:], n_cap)
    # log of the product of odds over each top-10 hit pattern.
    log_prod = [0.0] * (1 << m)
    for mask in range(1, 1 << m):
        low = mask & (-mask)
        i = low.bit_length() - 1
        log_prod[mask] = log_prod[mask ^ low] + logits[i]
    popcnt = [bin(mask).count("1") for mask in range(1 << m)]
    # den[k][n] = sum(W[:max(k, min(n, 10))]): the score denominator for
    # listing k picks when the week truly has n breakouts.
    den = [[0.0] * (n_cap + 1) for _ in range(m + 1)]
    for k in range(1, m + 1):
        for n in range(n_cap + 1):
            den[k][n] = sum(W[:max(k, min(n, MAX_PICKS))])
    pass_probs = {k: {t: 0.0 for t in thresholds} for k in range(m + 1)}
    exp_scores = {k: 0.0 for k in range(m + 1)}
    # k = 0: score 1 iff N = 0.
    pass_probs[0] = {t: n_dist.get(0, 0.0) for t in thresholds}
    exp_scores[0] = n_dist.get(0, 0.0)
    for n, pn in n_dist.items():
        if pn <= 0.0 or n < 0 or n > n_cap:
            continue
        if loge_all[n] == float("-inf"):
            continue
        for mask in range(1 << m):
            cnt = popcnt[mask]
            rem = n - cnt
            if rem < 0 or rem > len(logits) - m or loge_rest[rem] == float("-inf"):
                continue
            prob = math.exp(log_prod[mask] + loge_rest[rem] - loge_all[n]) * pn
            if prob <= 0.0:
                continue
            for k in range(1, m + 1):
                score = PATTERN_SUMS[mask][k] / den[k][n]
                exp_scores[k] += prob * score
                for t in thresholds:
                    if score >= t:
                        pass_probs[k][t] += prob
    return pass_probs, exp_scores


def choose_k(logits, n_dist):
    """Best list length k: maximise mean P(pass) over bars 0.2/0.4/0.6.

    Ties: higher P(pass at 0.4), then higher expected score, then smaller k.
    """
    pass_probs, exp_scores = _pattern_pass_probs(logits, n_dist)
    best_k, best_key = 0, None
    for k in sorted(pass_probs):
        pp = pass_probs[k]
        mean_pass = (pp[0.2] + pp[0.4] + pp[0.6]) / 3.0
        key = (mean_pass, pp[0.4], exp_scores[k], -k)
        if best_key is None or key > best_key:
            best_key, best_k = key, k
    return best_k, pass_probs, exp_scores


def expected_score_k(logits, n_dist, k):
    """E[score] of listing the top-k picks, under the joint model."""
    _, exp_scores = _pattern_pass_probs(logits, n_dist)
    return exp_scores.get(k, 0.0)


def sigma_for_nnz(nnz, sig_launch, sig_est, weak=False, weak_mult=1.0):
    """Residual sigma by positive-point count, smoothed at nnz=5.

    The launch/established step at nnz 4 -> 5 is abrupt (about a 1.5x
    drop in one extra positive day); nnz=5 takes the geometric mean
    so one extra positive day cannot halve the assumed noise. The
    exact launch/established values are fitted per round and live in
    weights.json (see TEST_RESULTS.md) -- they are deliberately not
    repeated here, so this docstring cannot drift from the artifact. Games with weak RECENT support (<= 2 positive days
    in the last 7, or >= 3 trailing zeros) get the fitted weak multiplier:
    six old positive points with a dead tail must not carry the
    "established" sigma of a game that is still active.
    """
    if nnz <= 4:
        base = sig_launch
    elif nnz == 5:
        base = math.sqrt(sig_launch * sig_est)
    else:
        base = sig_est
    return base * weak_mult if weak else base


def sigma_for_nnz_smooth(nnz, sig_launch, sig_est, weak=False, weak_mult=1.0):
    """Continuous-sigma alternative: log-linear interpolation.

    Same endpoints as sigma_for_nnz (launch at nnz <= 4, est at nnz
    >= 8) but no jumps: log sigma moves linearly in nnz between 4
    and 8, so the largest single-step factor is ~1.23 (nnz 4 -> 5)
    instead of ~1.51. Compared against the step version by nested
    LOOWO in R6 (see TEST_RESULTS.md); kept only if it wins.
    """
    if nnz <= 4:
        base = sig_launch
    elif nnz >= 8:
        base = sig_est
    else:
        f = (nnz - 4) / 4.0
        base = math.exp((1.0 - f) * math.log(sig_launch)
                        + f * math.log(sig_est))
    return base * weak_mult if weak else base


def combine_counts(prior_mix, pb, cfg, n_cap, log_prior_mix=None,
                   log_pb=None):
    """Final P(N=n) from the class prior mix and the Poisson-binomial.

    This is a TUNED LOGARITHMIC POOLING (geometric blend) of two
    distributions that both read the same week, not a Bayesian update on
    independent evidence: the class prior mix already conditions on week
    strength, and the candidate probabilities already use week features.
    Calling it a posterior would overstate the evidence; the blend
    weights (beta, gamma) are tuned on inner folds, and the uniform
    fallback keeps every count 0..n_cap supported. The prior is
    CENSORED at n_cap = min(18, #candidates): N is the ACTUAL number
    of breakouts among the candidates, which cannot exceed the
    candidate count, so prior mass above the candidate count piles
    onto the cap instead of being dropped. (An earlier write-up said
    the cap was 10 -- that confused three different numbers: the
    candidate count, the maximum of 10 picks, and the score
    denominator, which alone truncates the breakout count at 10. The
    count model keeps the actual N up to 18 for the conditional
    Bernoulli: with 20 equal-odds candidates and 18 breakouts, the
    per-candidate hit probability is 18/20, not 10/20.) In a
    one-candidate week the censoring is what lets a viral prior
    contribute at all: without it the prior mass above 1 vanished and
    the list choice rested on a single p < 0.5.

    The geometric blend runs ENTIRELY in log space: l_n =
    gamma*log P_class(n) + beta*log P_PB(n), normalised by
    log-sum-exp. The old float product prior[n]**gamma * pb[n]**beta
    underflows to 0.0 when both factors are ~1e-200 (or when either
    factor already underflowed to 0.0 while being built in float),
    and the code then silently fell back to the PB alone -- a
    different model with no trace. With log inputs (log_prior_mix,
    log_pb) the logs are taken before any exponentiation; without
    them they are taken from the normalised float inputs, which
    still fixes the product-underflow case. gamma=0 ignores the
    prior, beta=0 ignores the PB.

    cfg: {"mode": "class"|"pb"|"geo"|"mix", "beta":.., "gamma":..,
    "mix_w":.., "fb_w":..}. Every component is a normalised distribution
    over 0..n_cap; the fallback is a uniform mixture with a small tuned
    weight (never an additive floor, which can inflate P(N=0) by orders
    of magnitude: prior 1.0 x PB 2.66e-5 became 0.026 under the old 1e-3
    floor). gamma=0 ignores the prior, beta=0 ignores the PB.
    """
    mode = cfg.get("mode", "geo")
    beta = cfg.get("beta", 1.0)
    gamma = cfg.get("gamma", 1.0)
    mix_w = cfg.get("mix_w", 0.5)
    fb_w = cfg.get("fb_w", 0.0)
    # Censored prior: N cannot exceed the candidate count, so the
    # effective count is min(N, n_cap) with n_cap = min(18, #cands).
    # Prior mass above the cap therefore piles onto the cap instead of
    # vanishing. Without this, a viral prior (11..18 breakouts)
    # contributed nothing at all in a one-candidate week (n_cap = 1),
    # where the week evidence was silently discarded and the list
    # choice rested on a single p < 0.5. With >= 18 candidates the
    # viral prior 11..18 is fully supported and nothing is censored.
    prior = [0.0] * (n_cap + 1)
    tot_p = 0.0
    for n, v in prior_mix.items():
        if v <= 0 or n < 0:
            continue
        if n > n_cap:
            prior[n_cap] += v
        else:
            prior[n] += v
        tot_p += v
    if tot_p > 0:
        prior = [v / tot_p for v in prior]
    pbv = [(pb[n] if n < len(pb) else 0.0) for n in range(n_cap + 1)]
    tot_b = sum(pbv)
    if tot_b > 0:
        pbv = [v / tot_b for v in pbv]
    if mode == "class":
        base = prior
    elif mode == "pb":
        base = pbv
    elif mode == "mix":
        base = [(1.0 - mix_w) * prior[n] + mix_w * pbv[n]
                for n in range(n_cap + 1)]
    else:  # geo: log-domain geometric pooling, normalised by log-sum-exp.
        # Logs come from the caller's log-space inputs when given
        # (they survive probabilities that already underflowed to 0.0
        # in float); otherwise from the normalised float inputs, which
        # still fixes the product-underflow case (1e-200 * 1e-200).
        lp = []
        lb = []
        for n in range(n_cap + 1):
            if log_prior_mix is not None:
                lp.append(log_prior_mix.get(n, float("-inf")))
            else:
                lp.append(math.log(prior[n]) if prior[n] > 0
                          else float("-inf"))
            if log_pb is not None:
                lb.append(log_pb[n] if n < len(log_pb) else float("-inf"))
            else:
                lb.append(math.log(pbv[n]) if pbv[n] > 0
                          else float("-inf"))
        logs = []
        for n in range(n_cap + 1):
            a = 0.0 if gamma == 0 else (gamma * lp[n]
                                        if lp[n] != float("-inf")
                                        else float("-inf"))
            b = 0.0 if beta == 0 else (beta * lb[n]
                                       if lb[n] != float("-inf")
                                       else float("-inf"))
            logs.append(a + b if a != float("-inf") and b != float("-inf")
                        else float("-inf"))
        m = max(logs)
        if m == float("-inf"):
            base = list(pbv)
        else:
            base = [math.exp(v - m) if v != float("-inf") else 0.0
                    for v in logs]
            tot = sum(base)
            base = [v / tot for v in base] if tot > 0 else list(pbv)
    if fb_w > 0:
        uni = 1.0 / (n_cap + 1)
        base = [(1.0 - fb_w) * v + fb_w * uni for v in base]
    tot = sum(base)
    if tot <= 0:
        base = list(pbv)
        tot = sum(base)
    return {n: v / tot for n, v in enumerate(base)}


def _req_finite(weights, key, lo=None, hi=None, gt=None):
    """Require weights[key] present, a finite number, inside (lo, hi)."""
    if key not in weights:
        raise ValueError("weights missing required key %r" % key)
    v = weights[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("weights %s is not a number" % key)
    if not math.isfinite(v):
        raise ValueError("weights %s not finite" % key)
    if lo is not None and v < lo:
        raise ValueError("weights %s=%r below %r" % (key, v, lo))
    if hi is not None and v > hi:
        raise ValueError("weights %s=%r above %r" % (key, v, hi))
    if gt is not None and not v > gt:
        raise ValueError("weights %s=%r must be > %r" % (key, v, gt))
    return v


def validate_weights(weights):
    """Fail loudly on a weights file that does not match main.py.

    Checks (all fitted parameters, not just the ridge arrays):
    feature names/order match FEATURES; coef/mu/sd lengths match and sd
    > 0; every required scalar present, finite and in range (sigmas and
    class_sigma strictly positive, Platt a > 0, projection params in
    range); rank_variant is a known enum and the logistic branch has its
    coefficients when selected; count_cfg mode is a known enum with
    weights in [0, 1] (beta/gamma in [0, 2]); class centres finite and
    class names exactly none/quiet/normal/viral, class prior a
    distribution over the same four classes (booleans rejected as
    numbers everywhere: True is an int subclass in Python); n_dist a
    distribution per class with plain-int keys inside 0..N_MAX. (zip(coef,
    x, mu, sd) would silently truncate on a length mismatch, and a
    .get(..., 0.0) default would hide a missing intercept.)
    """
    if not isinstance(weights, dict):
        raise ValueError("weights must be a JSON object")
    feats = weights.get("features")
    if feats != FEATURES:
        raise ValueError("weights features != FEATURES "
                         "(%s vs %s)" % (feats, FEATURES))
    n = len(FEATURES)
    for key in ("coef", "mu", "sd"):
        vals = weights.get(key)
        if not isinstance(vals, list) or len(vals) != n:
            raise ValueError("weights %s length %s != %d"
                             % (key, len(vals) if isinstance(vals, list) else None, n))
    for key in ("coef", "mu", "sd"):
        for v in weights[key]:
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(v):
                raise ValueError("weights %s has non-finite value" % key)
    if min(weights["sd"]) <= 0:
        raise ValueError("weights sd must be > 0")
    # Required scalars: present (no silent .get default) and in range.
    _req_finite(weights, "intercept")
    _req_finite(weights, "platt_a", gt=0.0)
    _req_finite(weights, "platt_b")
    _req_finite(weights, "sigma", gt=0.0)
    _req_finite(weights, "sigma_launch", gt=0.0)
    _req_finite(weights, "sigma_est", gt=0.0)
    _req_finite(weights, "class_sigma", gt=0.0)
    _req_finite(weights, "l2", lo=0.0)
    _req_finite(weights, "shrink_c", lo=0.0)
    _req_finite(weights, "decay_rate", lo=0.0, hi=1.0)
    _req_finite(weights, "proj_d0", gt=0.0)
    _req_finite(weights, "proj_d1", lo=0.0)
    _req_finite(weights, "proj_rcap", gt=0.0, hi=1.0)
    _req_finite(weights, "s_med_w")
    if "sigma_weak_mult" in weights:
        _req_finite(weights, "sigma_weak_mult", lo=0.5, hi=2.0)
    if "target_log" in weights:
        _req_finite(weights, "target_log")
    # Week-class parameters: class names are restricted to the four
    # known kinds, and every value must be a real number (a bool is an
    # int subclass in Python and would otherwise pass as 0/1).
    centers = weights.get("class_centers")
    prior = weights.get("class_prior")
    if not isinstance(centers, dict) or not isinstance(prior, dict):
        raise ValueError("class_centers/class_prior must be objects")
    if set(centers) != {"none", "quiet", "normal", "viral"}:
        raise ValueError("class_centers keys must be "
                         "none/quiet/normal/viral, got %s"
                         % sorted(centers))
    if set(prior) != {"none", "quiet", "normal", "viral"}:
        raise ValueError("class_prior keys must be "
                         "none/quiet/normal/viral, got %s"
                         % sorted(prior))
    for c, v in centers.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(v):
            raise ValueError("class_centers[%r] not a finite number" % c)
    tot_prior = 0.0
    for c, v in prior.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(v) or v < 0:
            raise ValueError("class_prior[%r] invalid" % c)
        tot_prior += v
    if abs(tot_prior - 1.0) > 1e-6:
        raise ValueError("class_prior must sum to 1 (got %r)" % tot_prior)
    # Count distributions per class: non-negative, sum to 1, keys in range.
    n_dist = weights.get("n_dist")
    if not isinstance(n_dist, dict):
        raise ValueError("n_dist must be an object")
    if set(n_dist) != set(centers):
        raise ValueError("n_dist classes %s != class_centers classes %s"
                         % (sorted(n_dist), sorted(centers)))
    for c, dist in n_dist.items():
        if not isinstance(dist, dict) or not dist:
            raise ValueError("n_dist[%r] must be a non-empty object" % c)
        tot = 0.0
        for k, v in dist.items():
            if not isinstance(k, str):
                raise ValueError("n_dist[%r] key %r not a string" % (c, k))
            try:
                kk = int(k)
            except (TypeError, ValueError):
                raise ValueError("n_dist[%r] key %r not an int" % (c, k))
            if k != str(kk):
                raise ValueError("n_dist[%r] key %r not a plain int" % (c, k))
            if kk < 0 or kk > N_MAX:
                raise ValueError("n_dist[%r] count %d out of range" % (c, kk))
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(v) or v < 0:
                raise ValueError("n_dist[%r][%r] invalid" % (c, k))
            tot += v
        if abs(tot - 1.0) > 1e-6:
            raise ValueError("n_dist[%r] must sum to 1 (got %r)" % (c, tot))
    # Ranking variant enum + logistic coefficients when selected.
    variant = weights.get("rank_variant", "ridge")
    if variant not in ("ridge", "logistic", "blend"):
        raise ValueError("rank_variant %r unknown" % (variant,))
    if variant in ("logistic", "blend"):
        lc = weights.get("logreg_coef")
        if not isinstance(lc, list) or len(lc) != n:
            raise ValueError("logreg_coef length != %d" % n)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in lc):
            raise ValueError("logreg_coef has non-finite value")
        _req_finite(weights, "logreg_intercept")
        _req_finite(weights, "logreg_platt_a", gt=0.0)
        _req_finite(weights, "logreg_platt_b")
    # Count-combiner config: known mode, weights in range.
    cfg = weights.get("count_cfg")
    if not isinstance(cfg, dict):
        raise ValueError("count_cfg must be an object")
    mode = cfg.get("mode", "geo")
    if mode not in ("class", "pb", "geo", "mix"):
        raise ValueError("count_cfg mode %r unknown" % (mode,))
    for key, lo, hi in (("beta", 0.0, 2.0), ("gamma", 0.0, 2.0),
                        ("mix_w", 0.0, 1.0), ("fb_w", 0.0, 1.0)):
        if key in cfg:
            v = cfg[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(v) or v < lo or v > hi:
                raise ValueError("count_cfg %s=%r out of [%r, %r]"
                                 % (key, v, lo, hi))
    return True


def load_weights():
    with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as fh:
        weights = json.load(fh)
    validate_weights(weights)
    return weights


FEATURES = [
    "log_last3", "log_rate", "rate7", "growth7", "accel", "spike_ratio",
    "jump", "accel_slope",
    "fav", "sess", "log_age", "nnz", "log_need_ratio", "res_std",
    "log_visits", "last3_vs_mean", "rate_x_stay", "last3_x_stay",
    "log_last",
    "trail_zeros", "active_span", "prelaunch_zeros", "slope_log1p",
    "age_le4", "age_le7",
    "log_proj", "proj_r", "proj_D", "decay_w",
    "last_over_max", "post_peak",
    "rate_x_S", "loglast3_x_S", "newlaunch_x_S", "stay_x_S", "flat_proj",
    "nnz_small", "log_last_x_nnz",
    "drift", "rate_p50", "rate_p90", "est_p50", "growers",
    "med_logchg", "est_med_logchg", "logchg_iqr",
]
WFEATS = ["drift", "rate_p50", "rate_p90", "est_p50", "growers",
          "med_logchg", "est_med_logchg", "logchg_iqr"]


def rank_games(snap, weights):
    validate_weights(weights)
    games = snap.get("games") or []
    wk = week_feats(games)
    strength = week_strength(wk, weights.get("s_med_w", 25.0))
    feats_list = weights["features"]
    intercept = weights["intercept"]
    coef = weights["coef"]
    mu = weights["mu"]
    sd = weights["sd"]
    d0 = weights.get("proj_d0", 5.0)
    d1 = weights.get("proj_d1", 3.0)
    rcap = weights.get("proj_rcap", 0.35)
    decay = weights.get("decay_rate", 0.10)
    shrink_c = weights.get("shrink_c", 4.0)
    platt_a = weights.get("platt_a", 1.0)
    platt_b = weights.get("platt_b", 0.0)
    sig_launch = weights.get("sigma_launch", weights.get("sigma", 0.46))
    sig_est = weights.get("sigma_est", weights.get("sigma", 0.46))
    weak_mult = weights.get("sigma_weak_mult", 1.0)
    variant = weights.get("rank_variant", "ridge")
    logreg_coef = weights.get("logreg_coef")
    logreg_intercept = weights.get("logreg_intercept", 0.0)
    logreg_pa = weights.get("logreg_platt_a", 1.0)
    logreg_pb = weights.get("logreg_platt_b", 0.0)

    scored = []
    for g in games:
        if (g.get("visits") or 0) >= ELIGIBLE_MAX:
            continue
        f = game_feats(g)
        pt, r, dur, dw = proj_total(g, wk, d0, d1, rcap, decay, shrink_c)
        f["log_proj"] = math.log(max(pt, 1.0) / 100000.0)
        f["proj_r"] = r
        f["proj_D"] = dur
        f["decay_w"] = dw
        f.update(extra_feats(g, wk, strength))
        for k in WFEATS:
            f[k] = wk[k]
        x = [f[k] for k in feats_list]
        xs = [(v - m) / s for v, m, s in zip(x, mu, sd)]
        pred = intercept + sum(c * v for c, v in zip(coef, xs))
        # Weak recent support (few positive days in the last 7, or a
        # trailing-zero tail) inflates sigma: an old, now-dead game must
        # not carry the "established" sigma of an active one.
        dv = g.get("daily_visits") or []
        nnz7 = sum(1 for v in dv[-7:] if v > 0)
        weak = nnz7 <= 2 or f["trail_zeros"] >= 3
        sigma = sigma_for_nnz(f["nnz"], sig_launch, sig_est,
                              weak, weak_mult)
        z = (pred - TARGET_LOG) / sigma
        azb = platt_a * z + platt_b
        if variant == "ridge":
            # rank_key IS the calibrated logit; the count model below
            # works on logits directly (never on a clipped sigmoid).
            rank_key = azb
        else:
            zl = logreg_intercept + sum(
                c * v for c, v in zip(logreg_coef, xs))
            azb_l = logreg_pa * zl + logreg_pb
            # Blend: ONE consistent definition -- the probability is
            # the sigmoid of the mean logit, so the candidate the
            # count model sees (rank_key) and the ranking agree. (The
            # old code averaged the sigmoids for p but the logits for
            # rank_key, so a candidate could rank above another the
            # probability model preferred.)
            rank_key = azb_l if variant == "logistic" else 0.5 * (azb + azb_l)
        scored.append((rank_key, str(g["id"])))
    if not scored:
        return []
    # Rank by the calibrated LOGIT, not the sigmoid: sigmoid(40) and
    # sigmoid(50) both round to 1.0 in binary64, which would hand the
    # order to the (arbitrary) id. The id only breaks exact logit ties,
    # so the output stays byte-identical across runs. The same logits
    # feed the count model, so the saturation fix reaches the list
    # length decision too (not just the order).
    scored.sort(key=lambda t: (-t[0], t[1]))
    logits_sorted = [rk for rk, _ in scored]

    logcp = class_logprobs(strength, weights["class_centers"],
                           weights["class_sigma"], weights["class_prior"])
    cp = {c: math.exp(v) for c, v in logcp.items()}
    n_dist_raw = weights["n_dist"]
    prior_mix = {}
    for c, pc in cp.items():
        for ns, pn in n_dist_raw.get(c, {}).items():
            n = int(ns)
            prior_mix[n] = prior_mix.get(n, 0.0) + pc * pn
    n_cap = min(N_MAX, len(scored))
    # Log-space prior mix, censored at n_cap (mass above the cap piles
    # onto the cap, accumulated with logaddexp so no mass is lost to
    # float underflow). The float prior_mix above is kept for the
    # class/pb/mix combiner modes, which never multiply probabilities.
    log_prior_mix = {}
    for c, lpc in logcp.items():
        for ns, pn in n_dist_raw.get(c, {}).items():
            if pn <= 0:
                continue
            tgt = min(int(ns), n_cap)
            log_prior_mix[tgt] = _logaddexp(
                log_prior_mix.get(tgt, float("-inf")),
                lpc + math.log(pn))
    # Candidate-evidence combination: tuned logarithmic pooling of the
    # class prior mix and the Poisson-binomial count distribution (see
    # combine_counts). The old additive 1e-3 floor is gone: it inflated
    # P(N=0) 1000x in the critique's counterexample. The pooling gets
    # the LOG inputs: with 300 near-certain candidates the float PB
    # has P(N=0) = 0.0 (e^-3000 underflows) while the log value is a
    # finite -3000, and the prior mass on N=0 must survive it.
    pb = poisson_binomial(logits_sorted, n_cap)
    pb_log = poisson_binomial_log(logits_sorted, n_cap)
    cfg = weights.get("count_cfg", {})
    n_dist = combine_counts(prior_mix, pb, cfg, n_cap,
                            log_prior_mix=log_prior_mix, log_pb=pb_log)
    k, _, _ = choose_k(logits_sorted, n_dist)
    return [gid for _, gid in scored[:k]]


def main():
    # In the real sandbox the mounts are /input and /output; the local
    # process driver points at temp dirs through these env vars instead.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    inputs = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not inputs:
        raise SystemExit("no .in file in /input")
    in_name = inputs[0]
    case_id = in_name[:-3]
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    weights = load_weights()
    ranked = rank_games(snap, weights)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
