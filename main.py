#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (/input/<id>.in) and writes a ranked shortlist of at most
10 eligible (< 25,000 visits) game ids to /output/<id>.out.

Model: two logistic regressions fitted on the 12 public practice snapshots
(one for new launches, age <= 5 days; one for older games), over features
that describe a game's current level vs. what it still needs, the slope of
its daily visits, whether an old spike is fading, and its staying power
(favorites share and session length). A snapshot-level platform drift
(total and established games) infers the kind of week: a week where
nothing breaks out gets an empty list, a quiet week a short list, a viral
week the full 10. Pure standard library, deterministic, no network.
"""

import json
import math
import os
import sys

# --- fitted weights (logistic regression on the 12 practice snapshots) ---
# Feature order:
#  0 log(base/req)  1 slope_nz  2 up_frac  3 log(spike_past)  4 fav*10
#  5 sess/10  6 log(age)  7 is_new  8 log(last1/req)  9 log(g77)
#  10 resid_std  11 log(visits/age)
NEW = {
    "w": [0.391674, 0.513298, -0.009010, -0.694034, 0.622763, 0.322260,
          -0.349605, 0.0, 0.380316, 0.0, 0.369762, 0.286535],
    "b": -1.175547,
    "mu": [-2.246027, 0.008819, 0.417415, 0.058280, 0.515437, 1.287575,
           0.953523, 1.0, -2.266644, 0.0, 0.045198, 5.851503],
    "sd": [1.043639, 0.147091, 0.359067, 0.145748, 0.284550, 0.649438,
           0.503753, 1.0, 1.042575, 1.0, 0.072162, 1.033972],
}
STEADY = {
    "w": [0.478623, 1.014714, 0.150997, -0.439464, 0.416910, 0.430225,
          -0.009847, 0.0, 0.562729, 0.042747, -1.406726, 0.564277],
    "b": -2.533344,
    "mu": [-3.471603, 0.018398, 0.462102, 0.477900, 0.518011, 1.350030,
           4.012167, 0.0, -3.494684, 0.260988, 0.236011, 4.257697],
    "sd": [1.599566, 0.080804, 0.148310, 0.540773, 0.276161, 0.667352,
           1.238993, 1.0, 1.610885, 0.649319, 0.215296, 1.632857],
}
# Week-kind policy, from the established/total platform drift.
NONE_DE = 0.92      # established drift at/below this: a no-breakout week
VIRAL_DE = 1.20     # established drift at/above this: viral week
VIRAL_DT = 1.60     # total drift at/above this: viral week
NORMAL_DT = 1.28    # total drift at/above this: normal week (else quiet)
NORMAL_DE = 1.12    # established drift at/above this: normal week
K_QUIET = 3
K_NORMAL = 6
K_VIRAL = 10
THRESH = 0.05       # minimum breakout probability to list a game


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _log_slope(vals):
    """Per-day slope of log(daily + 1) by least squares; 0 for < 2 points."""
    n = len(vals)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = 0.0
    ys = []
    for v in vals:
        y = math.log(v + 1.0)
        ys.append(y)
        my += y
    my /= n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def _resid_std(vals):
    """Std of residuals of log(daily + 1) around its linear trend."""
    n = len(vals)
    if n < 4:
        return 0.0
    mx = (n - 1) / 2.0
    ys = [math.log(v + 1.0) for v in vals]
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    slope = num / den if den else 0.0
    inter = my - slope * mx
    var = 0.0
    for i, y in enumerate(ys):
        r = y - (inter + slope * i)
        var += r * r
    return math.sqrt(var / n)


def features(game):
    d = [int(v) for v in game.get("daily_visits") or []]
    visits = int(game.get("visits") or 0)
    age = int(game.get("days_since_release") or 1)
    if age < 1:
        age = 1
    need = max(100000 - visits, 1)
    req = need / 30.0
    nz = [v for v in d if v > 0]
    base = sum(nz[-3:]) / len(nz[-3:]) if nz else 0.0
    last1 = d[-1] if d else 0
    last7 = sum(d[-7:]) / len(d[-7:]) if d else 0.0
    first7 = sum(d[:7]) / len(d[:7]) if d else 0.0
    slope_nz = _log_slope(nz)
    ups = 0
    for a, b in zip(nz, nz[1:]):
        if b > a:
            ups += 1
    up_frac = ups / max(len(nz) - 1, 1)
    past = d[:-3]
    spike_past = (max(past) / base) if (past and base > 0) else 1.0
    fav = (float(game.get("favorites") or 0) / visits) if visits else 0.0
    sess = float(game.get("avg_session_min") or 0.0)
    is_new = 1.0 if age <= 5 else 0.0
    g77 = (last7 / first7) if (first7 > 0 and age > 7) else 1.0
    return [
        math.log((base + 1.0) / req),
        _clip(slope_nz, -0.2, 0.4),
        up_frac,
        _clip(math.log(max(spike_past, 1.0)), 0.0, 2.5),
        _clip(fav, 0.0, 0.12) * 10.0,
        _clip(sess, 0.0, 25.0) / 10.0,
        math.log(max(age, 1)),
        is_new,
        math.log((last1 + 1.0) / req),
        _clip(math.log(g77), -1.0, 1.6),
        min(1.0, _resid_std(nz)),
        math.log(max(visits / max(age, 1), 1.0)),
    ]


def _prob(feat, model):
    z = model["b"]
    for x, w, mu, sd in zip(feat, model["w"], model["mu"], model["sd"]):
        z += w * ((x - mu) / sd if sd > 1e-6 else 0.0)
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _drift(games, only_established):
    sel = [g for g in games if not only_established or int(g.get("visits") or 0) >= 25000]
    if not sel:
        return 1.0
    first = 0.0
    last = 0.0
    for g in sel:
        d = g.get("daily_visits") or []
        first += sum(d[:3])
        last += sum(d[-3:])
    return (last / first) if first > 0 else 1.0


def rank(snapshot):
    games = snapshot.get("games") or []
    drift_tot = _drift(games, False)
    drift_est = _drift(games, True)
    scored = []
    for g in games:
        try:
            visits = int(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        feat = features(g)
        model = NEW if feat[7] > 0.5 else STEADY
        scored.append((_prob(feat, model), gid))
    # Most likely breakout first; ties broken by id for determinism.
    scored.sort(key=lambda t: (-t[0], t[1]))
    if drift_est <= NONE_DE:
        kmax = 0
    elif drift_est >= VIRAL_DE or drift_tot >= VIRAL_DT:
        kmax = K_VIRAL
    elif drift_tot >= NORMAL_DT or drift_est >= NORMAL_DE:
        kmax = K_NORMAL
    else:
        kmax = K_QUIET
    return [gid for p, gid in scored if p >= THRESH][:kmax]


def main(argv):
    if len(argv) >= 3:
        in_dir, out_dir = None, None
        in_file, out_file = argv[1], argv[2]
        pairs = [(in_file, out_file)]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        if os.path.isdir(in_dir):
            names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
            pairs = [(os.path.join(in_dir, n),
                      os.path.join(out_dir, n[:-3] + ".out")) for n in names]
        elif len(argv) >= 2:
            pairs = [(argv[1], None)]
        else:
            pairs = []
    for in_path, out_path in pairs:
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            picks = rank(snapshot)
        except Exception:
            picks = []
        text = json.dumps({"ranked": picks}) + "\n"
        if out_path is None:
            sys.stdout.write(text)
        else:
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
