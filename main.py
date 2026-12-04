#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads a snapshot of Roblox game records from /input/<id>.in and writes a
ranked shortlist of at most 10 eligible game ids (under 25,000 total visits)
to /output/<id>.out -- the games most likely to pass 100,000 visits within
the 30 days after the snapshot.

Method
------
Two logistic regressions, fitted on the 12 public practice snapshots:
one for fresh launches (released 5 days ago or less) and one for older
games, because a launch ramp and a steady climb are different signals.
Each game is described by 12 features:

  * level vs. need: current daily visits (mean of the last three days
    with visits, and the last day alone) against the daily visits still
    needed to reach 100,000 in 30 days;
  * growth: the log-linear slope of daily visits over the days the game
    actually had visits, and the share of day-to-day rises;
  * faded-spike penalty: a big day long before the snapshot (max daily
    before the last 3 days, relative to the current level) is a one-day
    spike, not growth -- a recent high day is not penalised;
  * staying power: share of visits that became favorites, and average
    session length -- among fast growers, high favorites predict a much
    longer growth run;
  * smoothness and pace: scatter of log daily visits around their trend,
    and visits accumulated per day since release.

The snapshot itself sets how many games to list, through the platform
drift (last 3 days vs. first 3 days of daily visits, for all games and
for the established ones):

  * established games drifting down (ratio <= 0.92): a week where
    nothing breaks out, so the answer is an empty list;
  * quiet week: the 3 most likely games;
  * normal week: the 6 most likely;
  * viral week (established drift >= 1.20, or total drift >= 1.60):
    all 10.

Only games with a modelled breakout probability of at least 0.05 are
listed. Pure standard library, deterministic, no network.
"""

import json
import math
import os
import sys

# Fitted weights: logistic regression on the 12 practice snapshots
# (l2 = 10, class-weighted). Feature order:
#   0 log(base/req)  1 slope_nz  2 up_frac  3 log(spike_past)  4 fav*10
#   5 sess/10  6 log(age)  7 is_new  8 log(last1/req)  9 log(g77)
#   10 resid_std  11 log(visits/age)
_MODEL_NEW = {
    "w": (0.391674, 0.513298, -0.009010, -0.694034, 0.622763, 0.322260,
          -0.349605, 0.0, 0.380316, 0.0, 0.369762, 0.286535),
    "b": -1.175547,
    "mu": (-2.246027, 0.008819, 0.417415, 0.058280, 0.515437, 1.287575,
           0.953523, 1.0, -2.266644, 0.0, 0.045198, 5.851503),
    "sd": (1.043639, 0.147091, 0.359067, 0.145748, 0.284550, 0.649438,
           0.503753, 1.0, 1.042575, 1.0, 0.072162, 1.033972),
}
_MODEL_STEADY = {
    "w": (0.478623, 1.014714, 0.150997, -0.439464, 0.416910, 0.430225,
          -0.009847, 0.0, 0.562729, 0.042747, -1.406726, 0.564277),
    "b": -2.533344,
    "mu": (-3.471603, 0.018398, 0.462102, 0.477900, 0.518011, 1.350030,
           4.012167, 0.0, -3.494684, 0.260988, 0.236011, 4.257697),
    "sd": (1.599566, 0.080804, 0.148310, 0.540773, 0.276161, 0.667352,
           1.238993, 1.0, 1.610885, 0.649319, 0.215296, 1.632857),
}

# Week-kind policy thresholds (see module docstring).
_NONE_DE = 0.92
_VIRAL_DE = 1.20
_VIRAL_DT = 1.60
_NORMAL_DT = 1.28
_NORMAL_DE = 1.12
_K_QUIET = 3
_K_NORMAL = 6
_K_VIRAL = 10
_MIN_PROB = 0.05


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


def _trend_slope(values):
    """Least-squares slope of log(v + 1) against the day index."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = range(n)
    ys = [math.log(v + 1.0) for v in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den = sum((x - mean_x) ** 2 for x in xs)
    return num / den if den else 0.0


def _trend_scatter(values):
    """Population std of log(v + 1) around its linear trend."""
    n = len(values)
    if n < 4:
        return 0.0
    ys = [math.log(v + 1.0) for v in values]
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n
    num = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(ys))
    den = sum((i - mean_x) ** 2 for i in range(n))
    slope = num / den if den else 0.0
    intercept = mean_y - slope * mean_x
    var = sum((y - (intercept + slope * i)) ** 2 for i, y in enumerate(ys)) / n
    return math.sqrt(var)


def _game_features(game):
    daily = [int(v) for v in (game.get("daily_visits") or [])]
    visits = int(game.get("visits") or 0)
    age = max(int(game.get("days_since_release") or 1), 1)
    need = max(100000 - visits, 1)
    required_daily = need / 30.0

    nonzero = [v for v in daily if v > 0]
    recent = nonzero[-3:]
    base = sum(recent) / len(recent) if recent else 0.0
    last_day = daily[-1] if daily else 0
    last_week = sum(daily[-7:]) / len(daily[-7:]) if daily else 0.0
    first_week = sum(daily[:7]) / len(daily[:7]) if daily else 0.0

    slope = _trend_slope(nonzero)
    rises = sum(1 for a, b in zip(nonzero, nonzero[1:]) if b > a)
    up_share = rises / max(len(nonzero) - 1, 1)

    earlier = daily[:-3]
    old_spike = (max(earlier) / base) if (earlier and base > 0) else 1.0

    fav_share = float(game.get("favorites") or 0) / visits if visits else 0.0
    session = float(game.get("avg_session_min") or 0.0)
    fresh = 1.0 if age <= 5 else 0.0
    week_ratio = (last_week / first_week) if (first_week > 0 and age > 7) else 1.0

    return (
        math.log((base + 1.0) / required_daily),
        _clamp(slope, -0.2, 0.4),
        up_share,
        _clamp(math.log(max(old_spike, 1.0)), 0.0, 2.5),
        _clamp(fav_share, 0.0, 0.12) * 10.0,
        _clamp(session, 0.0, 25.0) / 10.0,
        math.log(age),
        fresh,
        math.log((last_day + 1.0) / required_daily),
        _clamp(math.log(week_ratio), -1.0, 1.6),
        min(1.0, _trend_scatter(nonzero)),
        math.log(max(visits / age, 1.0)),
    )


def _breakout_prob(feat, model):
    z = model["b"]
    for x, w, mu, sd in zip(feat, model["w"], model["mu"], model["sd"]):
        z += w * ((x - mu) / sd if sd > 1e-6 else 0.0)
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _platform_drift(games, established_only):
    """Last-3-days over first-3-days daily visits, summed over games."""
    chosen = [g for g in games
              if not established_only or int(g.get("visits") or 0) >= 25000]
    if not chosen:
        return 1.0
    first = 0.0
    last = 0.0
    for g in chosen:
        daily = g.get("daily_visits") or []
        first += sum(daily[:3])
        last += sum(daily[-3:])
    return (last / first) if first > 0 else 1.0


def rank(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    drift_all = _platform_drift(games, False)
    drift_est = _platform_drift(games, True)

    scored = []
    for game in games:
        try:
            visits = int(game.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        feat = _game_features(game)
        model = _MODEL_NEW if feat[7] > 0.5 else _MODEL_STEADY
        scored.append((_breakout_prob(feat, model), gid))
    # Most likely breakout first; id breaks ties for determinism.
    scored.sort(key=lambda item: (-item[0], item[1]))

    if drift_est <= _NONE_DE:
        limit = 0
    elif drift_est >= _VIRAL_DE or drift_all >= _VIRAL_DT:
        limit = _K_VIRAL
    elif drift_all >= _NORMAL_DT or drift_est >= _NORMAL_DE:
        limit = _K_NORMAL
    else:
        limit = _K_QUIET
    return [gid for prob, gid in scored if prob >= _MIN_PROB][:limit]


def _write_answer(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank(snapshot)
    except Exception:
        picks = []
    text = json.dumps({"ranked": picks}) + "\n"
    if out_path is None:
        sys.stdout.write(text)
        return
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main(argv):
    if len(argv) >= 3:
        _write_answer(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                _write_answer(os.path.join(in_dir, name),
                              os.path.join(out_dir, name[:-3] + ".out"))
        return 0
    if len(argv) >= 2:
        _write_answer(argv[1], None)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
