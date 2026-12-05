"""Undervisited Radar — R3 entry (re-authored from the design prose).

Reads one snapshot of Roblox game records and writes a ranked shortlist
of the eligible games (visits < 25,000) most likely to pass 100,000 visits
within the following 30 days.

Design (my implementation of the checklist design):
  * Ridge regression on log(final visits after 30 days), fitted on the
    12 public practice snapshots, over 46 per-game features in six
    groups: level/scale, trajectory, zero/age, projection, staying
    power/post-peak, and week context, plus an acceleration feature.
    The shipped weights.json may name a subset of these (chosen by
    experiment); the entry only ever uses the features its weights
    list, in FEATURES order.
  * A 30-day projection under four scenarios (grow / signed trend /
    plateau / decay). The scenario rate is the 7-day log-slope shrunk
    toward a week-conditioned prior, then CAPPED (R3 fix): extreme
    observed slopes are spikes that die, not growth that compounds —
    the empirical growth multiple collapses past a slope of ~0.35, so
    the scenario rate is capped at cap_rate and the slope features fed
    to the ridge are winsorized at winsor_slope. The dead gate (a game
    with a dead tail cannot grow) uses the OBSERVATIONAL slope, before
    shrinkage.
  * Per-day rates and the projection level are shrunk toward the
    cohort median (alpha = nnz / (nnz + shrink_c)) so a 1-day launch
    does not project like an established game at the same daily rate.
  * P(breakout) is a Platt-calibrated sigmoid over
    z = (predicted log-final - ln 100000) / sigma, with a per-group
    residual sigma (launch vs established, smoothed at nnz=5) and a
    weak-recent-support multiplier measured within sigma groups,
    shrunk halfway to 1 and capped at 1.10. Ranking uses the calibrated
    logit, never the saturating sigmoid.
  * The week kind (none / quiet / normal / viral) is classified from a
    strength index S built on the cohort's median slopes and median
    half log change, with Gaussian likelihoods around per-class
    centres. The class count prior (n_dist) is the EMPIRICAL breakout
    count distribution per class, with exact zeros — no smoothing —
    pooled in log-space with a Poisson-binomial distribution built
    from the candidates' calibrated logits, plus a small uniform
    fallback. The prior is censored at n_cap = min(18, #candidates),
    with the mass above the cap piling at the cap.
  * The list length k (including 0, the empty list) maximises the mean
    probability of passing the three bars 0.2 / 0.4 / 0.6, computed from
    the joint model: conditional on N = n breakouts, the breakout set
    follows a conditional-Bernoulli distribution over the candidates'
    odds (2^10 pattern enumeration over the top 10 plus a DP over the
    symmetric sums of the rest), so hits and the breakout count stay
    consistent.

Pure standard library, deterministic, no network, no randomness.
Input:  /input/<id>.in (or $MAKEFUN_INPUT_DIR/<id>.in)
Output: /output/<id>.out (or $MAKEFUN_OUTPUT_DIR/<id>.out) as
        {"ranked": [...ids...]}. Every *.in file found in the input
        directory is processed; the entrypoint is this file.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------- constants

ELIGIBLE_MAX = 25000
BREAKOUT_MIN = 100000
LN_BREAKOUT = math.log(100000.0)
MAX_PICKS = 10
N_CANDIDATES = 20
N_CAP_MAX = 18
CLASSES = ("none", "quiet", "normal", "viral")
BARS = (0.2, 0.4, 0.6)

# 46 features, in the order the ridge weights expect.
# (The lean 25-feature set was tried and REJECTED: it fixed the
# none-week classification via the S change but collapsed the viral
# weeks, p08 0.68 -> 0.28, p09 0.52 -> 0.29 — the recent-level
# features it dropped carry the viral signal. The full set is kept;
# subsets are chosen by experiment in the fit script, and the shipped
# weights.json names whichever subset wins.)
FEATURES = [
    # level / scale (20)
    "log_visits", "log_fav", "fav_rate", "log_sess", "log_age",
    "log_last", "log_last3", "log_last7", "log_mean14", "log_peak",
    "slope7", "slope14", "growth7", "growth14", "jump",
    "last_vs_prev7", "last_div_peak", "log_visits_per_day",
    "log_level", "log_old",
    # zero / age (6)
    "trail_zeros", "active_span", "prelaunch_zeros", "nnz7",
    "age_le4", "age_le7",
    # projection (4)
    "log_proj_total", "proj_rate", "proj_grow_w", "proj_plateau_w",
    # staying power / post-peak (7)
    "stay", "post_peak", "log_days_since_peak", "dead",
    "weak_support", "r7_pos", "spike_flag",
    # week context, same for every game in the snapshot (8)
    "rate_p50", "rate_p90", "est_p50", "med_logchg", "drift",
    "growers", "log_n_elig", "week_s",
    # acceleration (1)
    "accel_slope",
]
N_FEATURES = len(FEATURES)
assert N_FEATURES == 46


# ---------------------------------------------------------------- small math

def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    if n % 2:
        return xs[n // 2]
    return 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _percentile(xs, q):
    """Linear-interpolation percentile, q in [0, 1]."""
    if not xs:
        return None
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _logaddexp(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _winsor(x, cap):
    if x > cap:
        return cap
    if x < -cap:
        return -cap
    return x


def _log_slope(points):
    """OLS slope of log(value) on index for (index, value) points.

    Returns None when fewer than 3 positive points are given.
    """
    pts = [(t, math.log(v)) for (t, v) in points if v > 0]
    if len(pts) < 3:
        return None
    n = len(pts)
    mt = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mt) ** 2 for p in pts)
    if den == 0:
        return None
    return sum((p[0] - mt) * (p[1] - my) for p in pts) / den


def _half_log_change(post):
    """Mean log of the second half minus mean log of the first half.

    post is the post-release daily series. Returns None when either
    half has no positive day (the change is then un-estimable).
    """
    n = len(post)
    if n < 2:
        return None
    half = n // 2
    first = [math.log(v) for v in post[:half] if v > 0]
    second = [math.log(v) for v in post[half:] if v > 0]
    if not first or not second:
        return None
    return sum(second) / len(second) - sum(first) / len(first)


# ---------------------------------------------------------------- series stats

def post_release(series, age):
    """Split a daily series into (pre-release zeros, post-release part).

    One rule everywhere: the post-release part starts at
    max(0, len(series) - age). A game released fewer than len(series)
    days ago has zeros before its release; those zeros are not data.
    """
    start = max(0, len(series) - age)
    return start, series[start:]


def _trailing_zeros(post):
    n = 0
    for v in reversed(post):
        if v == 0:
            n += 1
        else:
            break
    return n


def _last_positive(post):
    """(index, value) of the last positive day, or (None, 0)."""
    for i in range(len(post) - 1, -1, -1):
        if post[i] > 0:
            return i, post[i]
    return None, 0


def _trend_level(post, window=7):
    """Fitted level at the last positive day of the last `window` days.

    A log-linear trend is fitted over the positive days of the window
    and evaluated at the last positive day's index. Falls back to the
    single positive value, or 0 when the window has none.
    """
    win = post[-window:] if len(post) > window else list(post)
    base = len(post) - len(win)
    pts = [(base + i, v) for i, v in enumerate(win) if v > 0]
    if not pts:
        return 0.0
    if len(pts) == 1:
        return float(pts[0][1])
    slope = _log_slope(pts)
    if slope is None:
        return float(pts[-1][1])
    n = len(pts)
    mt = sum(p[0] for p in pts) / n
    my = sum(math.log(p[1]) for p in pts) / n
    intercept = my - slope * mt
    last_t = pts[-1][0]
    return math.exp(intercept + slope * last_t)


def _growth_rate(post, days):
    """Per-day log growth rate between the two halves of the last days.

    The last `days` post-release days are split in halves; the rate is
    (log(mean second half + 1) - log(mean first half + 1)) / half_len.
    Returns None when either half is empty.
    """
    win = post[-days:] if len(post) > days else list(post)
    if len(win) < 2:
        return None
    half = len(win) // 2
    first = win[:half]
    second = win[half:]
    if not first or not second:
        return None
    m1 = sum(first) / len(first)
    m2 = sum(second) / len(second)
    return (math.log(m2 + 1.0) - math.log(m1 + 1.0)) / float(half)


def _accel(post):
    """Second-half slope minus first-half slope over days [-7:-3].

    The window is bounded to post-release days; a young flat game gets
    0, not a phantom acceleration from pre-release zeros.
    """
    win = post[-7:-3] if len(post) >= 7 else []
    if len(win) < 4:
        return 0.0
    half = len(win) // 2
    s1 = _log_slope([(i, v) for i, v in enumerate(win[:half])])
    s2 = _log_slope([(i, v) for i, v in enumerate(win[half:])])
    if s1 is None or s2 is None:
        return 0.0
    return s2 - s1


# ---------------------------------------------------------------- week context

def _game_series(game):
    """Per-game raw series stats shared by the week pass and the game pass."""
    series = list(game["daily_visits"])
    age = int(game["days_since_release"])
    pre, post = post_release(series, age)
    win7 = post[-7:] if len(post) > 7 else list(post)
    win14 = post
    pts7 = [(len(post) - len(win7) + i, v) for i, v in enumerate(win7)]
    pts14 = [(i, v) for i, v in enumerate(win14)]
    r7 = _log_slope(pts7)
    r14 = _log_slope(pts14)
    return {
        "series": series, "age": age, "pre": pre, "post": post,
        "r7": r7, "r14": r14,
        "nnz": sum(1 for v in post if v > 0),
        "nnz7": sum(1 for v in win7 if v > 0),
        "trail": _trailing_zeros(post),
    }


def week_context(games, cfg):
    """Cohort aggregates over the eligible games of one snapshot.

    Slopes are estimated only where they exist (>= 3 positive points);
    a game whose slope cannot be estimated is left out of the medians,
    never filled with 0. Group medians are plain medians of the
    estimated values.
    """
    elig = [g for g in games if int(g["visits"]) < ELIGIBLE_MAX]
    stats = [_game_series(g) for g in elig]
    slopes = [s["r7"] for s in stats if s["r7"] is not None]
    rate_p50 = _median(slopes) if slopes else 0.0
    rate_p90 = _percentile(slopes, 0.9) if slopes else 0.0
    growers = [s for s in slopes if s > 0]
    growers_share = (len(growers) / len(slopes)) if slopes else 0.0
    grower_med = _median(growers) if growers else rate_p50
    prior_r = growers_share * grower_med + (1.0 - growers_share) * rate_p50

    # Shrunk per-game rates (only where a slope was estimated).
    shrunk = []
    for s in stats:
        if s["r7"] is None:
            continue
        alpha = s["nnz7"] / (s["nnz7"] + cfg["shrink_c"])
        shrunk.append(alpha * s["r7"] + (1.0 - alpha) * prior_r)
    est_p50 = _median(shrunk) if shrunk else prior_r

    hlcs = []
    for s in stats:
        h = _half_log_change(s["post"])
        if h is not None:
            hlcs.append(h)
    med_logchg = _median(hlcs) if hlcs else 0.0

    # Cohort drift: mean per-day log change on comparable intervals,
    # over games with at least 4 post-release observations.
    drifts = []
    for s in stats:
        post = s["post"]
        if len(post) < 4:
            continue
        first_t, first_v = None, None
        last_t, last_v = None, None
        for i, v in enumerate(post):
            if v > 0:
                if first_t is None:
                    first_t, first_v = i, v
                last_t, last_v = i, v
        if first_t is None or last_t is None or last_t == first_t:
            continue
        drifts.append((math.log(last_v) - math.log(first_v)) / (last_t - first_t))
    drift = sum(drifts) / len(drifts) if drifts else 0.0

    week_s = 100.0 * (rate_p50 + est_p50) + 100.0 * med_logchg
    return {
        "elig": elig, "stats": stats,
        "rate_p50": rate_p50, "rate_p90": rate_p90,
        "est_p50": est_p50, "med_logchg": med_logchg,
        "drift": drift, "growers": growers_share,
        "prior_r": prior_r, "grower_med": grower_med,
        "week_s": week_s, "n_elig": len(elig),
    }


# ---------------------------------------------------------------- projection

def _scenario_total(level, rate, gap, days=30):
    """Sum of level * exp(rate * (gap + t)) for t = 1..days.

    The projection clock starts at the last positive day, so the first
    projected day sits `gap` (trailing zeros) after it: a dying tail
    decays through the gap instead of resuming at full level.
    """
    if level <= 0:
        return 0.0
    if rate == 0.0:
        return level * float(days)
    first = math.exp(rate * (gap + 1))
    # geometric sum: first * (exp(rate*days) - 1) / (exp(rate) - 1)
    try:
        return level * first * (math.exp(rate * days) - 1.0) / (math.exp(rate) - 1.0)
    except OverflowError:
        return float("inf")


def project(game, stat, ctx, cfg):
    """30-day projection for one game under four scenarios.

    Returns (proj_total, rate_capped, grow_weight, plateau_weight, dead).
    The scenario rate is the shrunk 7-day slope, CAPPED at cap_rate
    (extreme slopes are spikes that die). The dead gate uses the
    OBSERVATIONAL slope, before shrinkage: a game whose tail is dead
    cannot grow, whatever the week prior says.
    """
    post = stat["post"]
    level_raw = _trend_level(post)
    # Shrink the projection level toward the cohort median log level
    # (a 1-day launch must not project like an established game).
    # The cohort median log level is computed by the caller through ctx.
    med_log_level = ctx["med_log_level"]
    alpha_l = stat["nnz"] / (stat["nnz"] + cfg["shrink_c"]) if stat["nnz"] else 0.0
    if level_raw > 0:
        log_level = alpha_l * math.log(level_raw) + (1.0 - alpha_l) * med_log_level
        level = math.exp(log_level)
    else:
        level = 0.0

    r_obs = stat["r7"]
    if r_obs is None:
        rate = ctx["prior_r"]
    else:
        alpha = stat["nnz7"] / (stat["nnz7"] + cfg["shrink_c"])
        rate = alpha * r_obs + (1.0 - alpha) * ctx["prior_r"]
    rate = min(rate, cfg["cap_rate"])

    trail = stat["trail"]
    dead = (trail >= 3 and r_obs is not None and r_obs <= 0.0) or trail >= 5

    stay = (float(game["favorites"]) / max(1, int(game["visits"]))) * float(game["avg_session_min"])
    stay_n = min(max(stay, 0.0), 2.0) / 2.0
    if dead:
        w_trend, w_grow, w_plateau, w_decay = 0.65, 0.0, 0.0, 0.35
        trend_rate = min(rate, -cfg["decay"])
    else:
        w_trend = 0.40
        w_grow = 0.30 * stay_n * (1.0 if rate > 0 else 0.0) * (0.5 if trail >= 2 else 1.0)
        w_plateau = 0.20 * (0.5 + 0.5 * stay_n)
        w_decay = 0.10 + (0.20 if rate < 0 else 0.0) + (0.20 if trail >= 3 else 0.0)
        trend_rate = rate
    total_w = w_trend + w_grow + w_plateau + w_decay
    w_trend, w_grow, w_plateau, w_decay = (
        w_trend / total_w, w_grow / total_w,
        w_plateau / total_w, w_decay / total_w)

    grow_rate = max(rate, 0.0)
    total = (
        w_trend * _scenario_total(level, trend_rate, trail)
        + w_grow * _scenario_total(level, grow_rate, trail)
        + w_plateau * _scenario_total(level, 0.0, trail)
        + w_decay * _scenario_total(level, -cfg["decay"], trail)
    )
    return total, rate, w_grow, w_plateau, dead, level


# ---------------------------------------------------------------- features

def game_features(game, stat, ctx, cfg):
    """All 46 features for one game, as a dict keyed by FEATURES name.

    The caller selects whichever subset the weights name; the ridge
    never sees a feature the weights do not list.
    """
    post = stat["post"]
    series = stat["series"]
    age = stat["age"]
    visits = int(game["visits"])
    fav = int(game["favorites"])
    sess = float(game["avg_session_min"])
    fav_rate = fav / max(1, visits)

    last = post[-1] if post else 0
    last3 = post[-3:] if len(post) > 3 else list(post)
    last7 = post[-7:] if len(post) > 7 else list(post)
    mean3 = sum(last3) / len(last3) if last3 else 0.0
    mean7 = sum(last7) / len(last7) if last7 else 0.0
    mean14 = sum(post) / len(post) if post else 0.0
    peak = max(post) if post else 0
    r7 = stat["r7"]
    r14 = stat["r14"]
    g7 = _growth_rate(post, 7)
    g14 = _growth_rate(post, 14)
    prev3 = post[-4:-1] if len(post) > 1 else []
    prev3_mean = sum(prev3) / len(prev3) if prev3 else 0.0
    jump = math.log((last + 1.0) / (prev3_mean + 1.0))
    first7 = post[-7:-4] if len(post) >= 7 else (post[:-3] if len(post) > 3 else [])
    first7_mean = sum(first7) / len(first7) if first7 else 0.0
    last_vs_prev7 = math.log((mean3 + 1.0) / (first7_mean + 1.0))

    peak_idx = None
    for i, v in enumerate(post):
        if v == peak and peak > 0:
            peak_idx = i
    if peak_idx is None:
        days_since_peak = 0
        post_peak = 0.0
    else:
        days_since_peak = (len(post) - 1) - peak_idx
        post_peak = days_since_peak / max(1, len(post))

    proj_total, rate, w_grow, w_plateau, dead, level = project(game, stat, ctx, cfg)
    weak = 1.0 if (stat["nnz7"] <= 2 or stat["trail"] >= 3) else 0.0
    accel = _accel(post)

    return {
        "log_visits": math.log(max(1, visits)),
        "log_fav": math.log(1.0 + fav),
        "fav_rate": fav_rate,
        "log_sess": math.log(max(0.1, sess)),
        "log_age": math.log(max(1, age)),
        "log_last": math.log(1.0 + last),
        "log_last3": math.log(1.0 + mean3),
        "log_last7": math.log(1.0 + mean7),
        "log_mean14": math.log(1.0 + mean14),
        "log_peak": math.log(1.0 + peak),
        "slope7": _winsor(r7, cfg["winsor_slope"]) if r7 is not None else 0.0,
        "slope14": _winsor(r14, cfg["winsor_slope"]) if r14 is not None else 0.0,
        "growth7": _winsor(g7, cfg["winsor_slope"]) if g7 is not None else 0.0,
        "growth14": _winsor(g14, cfg["winsor_slope"]) if g14 is not None else 0.0,
        "jump": jump,
        "last_vs_prev7": last_vs_prev7,
        "last_div_peak": (last / peak) if peak > 0 else 0.0,
        "log_visits_per_day": math.log(max(1, visits) / max(1, age)),
        "log_level": math.log(1.0 + level),
        "log_old": math.log(1.0 + max(0, visits - sum(series))),
        "trail_zeros": float(stat["trail"]),
        "active_span": float(stat["nnz"]),
        "prelaunch_zeros": float(stat["pre"]),
        "nnz7": float(stat["nnz7"]),
        "age_le4": 1.0 if age <= 4 else 0.0,
        "age_le7": 1.0 if age <= 7 else 0.0,
        "log_proj_total": math.log(1.0 + proj_total),
        "proj_rate": rate,
        "proj_grow_w": w_grow,
        "proj_plateau_w": w_plateau,
        "stay": fav_rate * sess,
        "post_peak": post_peak,
        "log_days_since_peak": math.log(1.0 + days_since_peak),
        "dead": 1.0 if dead else 0.0,
        "weak_support": weak,
        "r7_pos": 1.0 if (r7 is not None and r7 > 0) else 0.0,
        "spike_flag": 1.0 if (r7 is not None and r7 > 0.35) else 0.0,
        "rate_p50": ctx["rate_p50"],
        "rate_p90": ctx["rate_p90"],
        "est_p50": ctx["est_p50"],
        "med_logchg": ctx["med_logchg"],
        "drift": ctx["drift"],
        "growers": ctx["growers"],
        "log_n_elig": math.log(max(1, ctx["n_elig"])),
        "week_s": ctx["week_s"],
        "accel_slope": _winsor(accel, cfg["winsor_accel"]),
    }


def snapshot_features(games, cfg, features=None):
    """Features for every eligible game of a snapshot, plus week context.

    Returns (rows, ids, stats, ctx) where rows are feature vectors in
    `features` order (default: all of FEATURES), aligned with ids.
    """
    if features is None:
        features = FEATURES
    ctx = week_context(games, cfg)
    # Cohort median log level, for the projection-level shrinkage.
    log_levels = []
    for s in ctx["stats"]:
        lv = _trend_level(s["post"])
        if lv > 0:
            log_levels.append(math.log(lv))
    ctx["med_log_level"] = _median(log_levels) if log_levels else 0.0
    rows, ids, stats = [], [], []
    for g, s in zip(ctx["elig"], ctx["stats"]):
        f = game_features(g, s, ctx, cfg)
        rows.append([f[name] for name in features])
        ids.append(g["id"])
        stats.append(s)
    return rows, ids, stats, ctx


# ---------------------------------------------------------------- ridge + calibration

def cfg_from_weights(w):
    """The small config the feature/projection code needs."""
    return {
        "shrink_c": w["shrink_c"],
        "decay": w["decay"],
        "cap_rate": w["cap_rate"],
        "winsor_slope": w["winsor_slope"],
        "winsor_accel": w["winsor_accel"],
    }


def predict_log_final(row, w):
    """Ridge prediction of log(final visits) for one feature row."""
    mu, sd, coef = w["mu"], w["sd"], w["coef"]
    total = w["intercept"]
    for i in range(len(w["features"])):
        total += coef[i] * (row[i] - mu[i]) / sd[i]
    return total


def sigma_for(stat, w):
    """Residual sigma for one game, by support group.

    Launch games (nnz <= 4) are noisier than established ones; the
    step is smoothed at nnz = 5 with the geometric mean of the two.
    Games with weak recent support get the within-group multiplier
    (shrunk halfway to 1 and capped at 1.10 when it was fitted).
    """
    nnz = stat["nnz"]
    if nnz <= 4:
        sig = w["sigma_launch"]
    elif nnz == 5:
        sig = math.sqrt(w["sigma_launch"] * w["sigma_est"])
    else:
        sig = w["sigma_est"]
    if stat["nnz7"] <= 2 or stat["trail"] >= 3:
        sig *= w["weak_mult"]
    return sig


def calibrated_logit(pred, stat, w):
    """Calibrated logit of P(breakout) from a ridge prediction."""
    z = (pred - LN_BREAKOUT) / sigma_for(stat, w)
    return w["platt_a"] * z + w["platt_b"]


# ---------------------------------------------------------------- week class

def class_probs(week_s, w):
    """Posterior over week kinds from the strength index S."""
    prior = w["class_prior"]
    centers = w["class_centers"]
    sig = w["class_sigma"]
    raw = {}
    total = 0.0
    for c in CLASSES:
        like = math.exp(-((week_s - centers[c]) ** 2) / (2.0 * sig * sig))
        raw[c] = prior[c] * like
        total += raw[c]
    if total <= 0:
        return {c: prior[c] for c in CLASSES}
    return {c: raw[c] / total for c in CLASSES}


def n_prior(probs, w, n_cap):
    """Class-mixture count prior, censored at n_cap.

    The per-class n_dist is empirical (exact zeros, no smoothing);
    mass above n_cap piles at n_cap.
    """
    out = {n: 0.0 for n in range(n_cap + 1)}
    for c in CLASSES:
        pc = probs[c]
        if pc <= 0:
            continue
        for key, val in w["n_dist"][c].items():
            n = int(key)
            if n > n_cap:
                out[n_cap] += pc * val
            else:
                out[n] += pc * val
    total = sum(out.values())
    if total <= 0:
        return {n: 1.0 / (n_cap + 1) for n in range(n_cap + 1)}
    return {n: out[n] / total for n in range(n_cap + 1)}


# ---------------------------------------------------------------- count model

def _pb_log_dist(logits):
    """Log P(N = n) for a Poisson-binomial over sigmoid(logits)."""
    dp = [-math.inf] * (len(logits) + 1)
    dp[0] = 0.0
    for lg in logits:
        p = _sigmoid(lg)
        logp = math.log(p) if p > 0 else -math.inf
        logq = math.log(1.0 - p) if p < 1 else -math.inf
        ndp = [-math.inf] * (len(logits) + 1)
        for n in range(len(logits) + 1):
            best = -math.inf
            if dp[n] > -math.inf and logq > -math.inf:
                best = _logaddexp(best, dp[n] + logq)
            if n > 0 and dp[n - 1] > -math.inf and logp > -math.inf:
                best = _logaddexp(best, dp[n - 1] + logp)
            ndp[n] = best
        dp = ndp
    return dp


def _symmetric_log_sums(log_odds):
    """log e_m for m = 0..len(log_odds): elementary symmetric sums of odds."""
    dp = [-math.inf] * (len(log_odds) + 1)
    dp[0] = 0.0
    for lo in log_odds:
        ndp = list(dp)
        for m in range(1, len(log_odds) + 1):
            if dp[m - 1] > -math.inf:
                ndp[m] = _logaddexp(ndp[m], dp[m - 1] + lo)
        dp = ndp
    return dp


def _score_weights(k_max):
    """1 / log2(i + 1) for ranks i = 1..k_max (the score numerator weights)."""
    return [1.0 / math.log2(i + 1.0) for i in range(1, k_max + 1)]


def choose_k(cand_logits, n_dist, w):
    """List length k (0..10) maximising mean P(pass) over the three bars.

    cand_logits: calibrated logits of the candidates, best first
    (at most 20). n_dist: combined P(N = n) over 0..n_cap.
    Conditional on N = n, the breakout set follows a conditional
    Bernoulli over the candidates' odds; the 2^10 hit patterns among
    the top 10 are enumerated and the rest handled by a DP over the
    symmetric sums of the remaining candidates' odds.
    """
    n_cand = len(cand_logits)
    if n_cand == 0:
        return 0
    n_cap = min(N_CAP_MAX, n_cand)
    top = cand_logits[:MAX_PICKS]
    n_top = len(top)
    rest = cand_logits[MAX_PICKS:]
    log_e_all = _symmetric_log_sums(cand_logits)
    log_e_rest = _symmetric_log_sums(rest)

    # Patterns over the top 10: (mask, hits, sum of hit logits).
    patterns = []
    for mask in range(1 << n_top):
        hits = 0
        s = 0.0
        for i in range(n_top):
            if mask & (1 << i):
                hits += 1
                s += top[i]
        patterns.append((mask, hits, s))

    # log P(pattern | N = n) for every pattern and n.
    logp_pat = {}
    for n in range(n_cap + 1):
        if log_e_all[n] == -math.inf:
            continue
        for (mask, hits, s) in patterns:
            m = n - hits
            if m < 0 or m > len(rest):
                continue
            if log_e_rest[m] == -math.inf:
                continue
            logp_pat[(n, mask)] = s + log_e_rest[m] - log_e_all[n]

    wts = _score_weights(MAX_PICKS)
    # Denominator of the score for (k, n): sum of weights to max(k, min(n,10)).
    best_k, best_val = 0, -1.0
    k_max = min(MAX_PICKS, n_cand)
    for k in range(0, k_max + 1):
        if k == 0:
            # Empty list scores 1 iff N = 0, else 0 — at every bar.
            val = n_dist.get(0, 0.0)
            if val > best_val:
                best_k, best_val = k, val
            continue
        # Group patterns by their hit mask inside the top k.
        group = {}
        for (mask, hits, s) in patterns:
            sub = mask & ((1 << min(k, n_top)) - 1)
            group.setdefault(sub, []).append(mask)
        # P(pass bar | N = n, k) for each n and bar.
        exp_pass = 0.0
        for bar in BARS:
            p_pass = 0.0
            for n in range(n_cap + 1):
                pn = n_dist.get(n, 0.0)
                if pn <= 0:
                    continue
                denom_n = sum(wts[:max(k, min(n, MAX_PICKS))])
                pass_n = 0.0
                for sub, masks in group.items():
                    numer = 0.0
                    for i in range(min(k, n_top)):
                        if sub & (1 << i):
                            numer += wts[i]
                    if numer / denom_n < bar:
                        continue
                    for mask in masks:
                        lp = logp_pat.get((n, mask))
                        if lp is not None:
                            pass_n += math.exp(lp)
                p_pass += pn * pass_n
            exp_pass += p_pass
        val = exp_pass / len(BARS)
        if val > best_val:
            best_k, best_val = k, val
    return best_k


# ---------------------------------------------------------------- entry pipeline

def rank_games(snapshot, w):
    """Ranked shortlist (list of game ids) for one snapshot dict."""
    games = snapshot.get("games", [])
    cfg = cfg_from_weights(w)
    rows, ids, stats, ctx = snapshot_features(games, cfg, w["features"])
    if not ids:
        return []
    scored = []
    for row, gid, st in zip(rows, ids, stats):
        pred = predict_log_final(row, w)
        logit = calibrated_logit(pred, st, w)
        scored.append((logit, gid))
    # Best logit first; id only breaks exact ties.
    scored.sort(key=lambda t: (-t[0], t[1]))
    cand_logits = [s[0] for s in scored[:N_CANDIDATES]]
    probs = class_probs(ctx["week_s"], w)
    n_cap = min(N_CAP_MAX, len(cand_logits))
    prior = n_prior(probs, w, n_cap)
    pb = _pb_log_dist(cand_logits)
    beta = w["count_cfg"]["beta"]
    gamma = w["count_cfg"]["gamma"]
    fb = w["count_cfg"]["fb_w"]
    pooled = {}
    tot = 0.0
    for n in range(n_cap + 1):
        lp = math.log(prior[n]) if prior[n] > 0 else -math.inf
        lpb = pb[n] if n < len(pb) else -math.inf
        if lp == -math.inf or lpb == -math.inf:
            pooled[n] = 0.0
        else:
            pooled[n] = math.exp(gamma * lp + beta * lpb)
        tot += pooled[n]
    n_dist = {}
    for n in range(n_cap + 1):
        base = pooled[n] / tot if tot > 0 else 0.0
        n_dist[n] = (1.0 - fb) * base + fb / (n_cap + 1)
    k = choose_k(cand_logits, n_dist, w)
    return [gid for (_, gid) in scored[:k]]


# ---------------------------------------------------------------- weights

def validate_weights(w):
    """Strict checks: no silent defaults anywhere."""
    if not isinstance(w, dict):
        raise ValueError("weights must be an object")
    for key in ("features", "coef", "mu", "sd", "intercept", "l2",
                "shrink_c", "decay", "cap_rate", "winsor_slope",
                "winsor_accel", "platt_a", "platt_b", "sigma_launch",
                "sigma_est", "weak_mult", "class_centers", "class_sigma",
                "class_prior", "n_dist", "count_cfg"):
        if key not in w:
            raise ValueError("weights missing key: %s" % key)
    if list(w["features"]) != FEATURES:
        # A subset is allowed (chosen by experiment); it must be an
        # ordered subsequence of FEATURES, with no repeats or unknowns.
        seen = set()
        prev = -1
        for name in w["features"]:
            if name in seen or name not in FEATURES:
                raise ValueError("feature list has a repeat or unknown name")
            seen.add(name)
            idx = FEATURES.index(name)
            if idx <= prev:
                raise ValueError("feature list is not in FEATURES order")
            prev = idx
    for key in ("coef", "mu", "sd"):
        if len(w[key]) != len(w["features"]):
            raise ValueError("weights %s has wrong length" % key)
        for v in w[key]:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ValueError("weights %s holds a non-number" % key)
            if not math.isfinite(v):
                raise ValueError("weights %s holds a non-finite value" % key)
    for v in w["sd"]:
        if v <= 0:
            raise ValueError("feature sd must be > 0")
    for key in ("intercept", "l2", "shrink_c", "decay", "cap_rate",
                "winsor_slope", "winsor_accel", "platt_a", "platt_b",
                "sigma_launch", "sigma_est", "weak_mult", "class_sigma"):
        v = w[key]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError("weights %s is not a finite number" % key)
    if w["platt_a"] <= 0:
        raise ValueError("platt_a must be > 0")
    if w["sigma_launch"] <= 0 or w["sigma_est"] <= 0 or w["class_sigma"] <= 0:
        raise ValueError("sigma values must be > 0")
    if not (0.0 <= w["weak_mult"] <= 2.0):
        raise ValueError("weak_mult out of range")
    if w["l2"] < 0 or w["shrink_c"] <= 0 or w["decay"] < 0:
        raise ValueError("hyperparameters out of range")
    if not (0.0 < w["cap_rate"] <= 1.0):
        raise ValueError("cap_rate out of range")
    if not (0.0 < w["winsor_slope"] <= 1.0):
        raise ValueError("winsor_slope out of range")
    if set(w["class_centers"].keys()) != set(CLASSES):
        raise ValueError("class_centers must name exactly the four classes")
    if set(w["class_prior"].keys()) != set(CLASSES):
        raise ValueError("class_prior must name exactly the four classes")
    if abs(sum(w["class_prior"].values()) - 1.0) > 1e-6:
        raise ValueError("class_prior must sum to 1")
    for c in CLASSES:
        if not isinstance(w["class_centers"][c], (int, float)):
            raise ValueError("class center for %s is not a number" % c)
        if not isinstance(w["n_dist"].get(c), dict):
            raise ValueError("n_dist for %s is not an object" % c)
        tot = 0.0
        for key, val in w["n_dist"][c].items():
            if not key.isdigit() or not (0 <= int(key) <= N_CAP_MAX):
                raise ValueError("n_dist key %r for %s is not a plain int 0..18" % (key, c))
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise ValueError("n_dist value for %s is not a number" % c)
            tot += val
        if abs(tot - 1.0) > 1e-6:
            raise ValueError("n_dist for %s must sum to 1" % c)
    cc = w["count_cfg"]
    for key in ("beta", "gamma", "fb_w"):
        if key not in cc:
            raise ValueError("count_cfg missing %s" % key)
        if not isinstance(cc[key], (int, float)) or isinstance(cc[key], bool):
            raise ValueError("count_cfg %s is not a number" % key)
    if not (0.0 <= cc["beta"] <= 5.0 and 0.0 <= cc["gamma"] <= 5.0):
        raise ValueError("count beta/gamma out of range")
    if not (0.0 <= cc["fb_w"] < 0.5):
        raise ValueError("count fb_w out of range")
    return w


def load_weights():
    """Load weights.json from beside this file."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as fh:
        w = json.load(fh)
    return validate_weights(w)


# ---------------------------------------------------------------- io

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    w = load_weights()
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name)) as fh:
            snapshot = json.load(fh)
        ranked = rank_games(snapshot, w)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
