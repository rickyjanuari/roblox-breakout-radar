# Roblox Breakout Radar

A program that reads one snapshot of Roblox game records and ranks the
under-visited games (under 25,000 total visits) most likely to pass
100,000 visits within the next 30 days.

## Run

The grader mounts one snapshot at `/input/<id>.in` and reads the answer
from `/output/<id>.out`:

```sh
python3 main.py
```

For a local check on a single file:

```sh
python3 main.py path/to/snapshot.in path/to/answer.out
```

Pure Python standard library, deterministic, no network. Runs in ~0.01 s
per snapshot.

## How it ranks

Two logistic regressions fitted on the 12 public practice snapshots that
ship with the bounty kit — one for new launches (released 5 days ago or
less) and one for older games — because a launch ramp and a steady climb
are different signals.

Per game, the features are:

- **Level vs. need** — current daily visits (mean of the last three
  non-zero days, and the last day) against the daily visits still needed
  to reach 100,000 in 30 days.
- **Growth** — the log-linear slope of daily visits over the days the
  game actually had visits, plus the share of day-to-day rises.
- **Spike penalty** — a big day long before the snapshot that has since
  faded (max daily before the last 3 days, relative to the current level)
  is a one-day spike, not growth. A recent high day is not penalised.
- **Staying power** — share of visits that became favorites, and average
  session length. Among fast growers, high favorites predict a much
  longer growth run.
- **Smoothness and pace** — residual scatter around the growth trend, and
  visits accumulated per day since release.

The snapshot itself sets the list length, through the platform drift
(last 3 days vs. first 3 days of daily visits, for all games and for the
established ones):

- Established games drifting down (ratio ≤ 0.92): a week where nothing
  breaks out — the answer is an empty list.
- Quiet week: the 3 most likely games.
- Normal week: the 6 most likely.
- Viral week (established drift ≥ 1.20, or total drift ≥ 1.60): all 10.

Only games with a modelled breakout probability of at least 0.05 are
listed. Every pick is an eligible game, at most 10, most likely first.

## Results on the public examples

Scored with the kit's own checker (`examples/reference/checker/pack/main.ts`):

| case | kind | score | bar 0.4 |
| --- | --- | --- | --- |
| ex1 | example | 1.000 | pass |
| p01–p03 | quiet | 0.296 / 0.296 / 0.765 | 1 of 3 |
| p04–p06 | normal | 0.342 / 0.494 / 0.390 | 1 of 3 |
| p07–p09 | viral | 0.646 / 0.864 / 0.620 | 3 of 3 |
| p10–p12 | no breakout | 1.000 / 1.000 / 1.000 | 3 of 3 |

8 of the 12 practice snapshots pass at the 0.4 bar (9 of 13 cases
including the example). Leave-one-snapshot-out validation of the same
model and policy gives the same 8 of 12, so the result is not fitted to
one lucky week. The remaining misses are mostly games that were flat at
the snapshot and only started rising afterwards — nothing in the data
shows those coming.
