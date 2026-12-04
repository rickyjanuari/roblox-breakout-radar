# Roblox Breakout Radar

Reads one snapshot of Roblox game records and ranks the under-visited
games (under 25,000 total visits) most likely to pass 100,000 visits
within the next 30 days.

## Running it

The grader mounts a snapshot at `/input/<id>.in` and reads the answer
from `/output/<id>.out`:

```sh
python3 main.py
```

A single file can be checked locally with:

```sh
python3 main.py path/to/snapshot.in path/to/answer.out
```

Pure Python standard library, deterministic, no network, about 0.01 s
per snapshot.

## Ranking method

Two logistic regressions fitted on the kit's 12 public practice
snapshots: one for fresh launches (released at most 5 days ago) and one
for older games. A launch ramp and a steady climb carry different
information, so they get separate models.

Each game is scored from 12 features:

- **Level vs. need** — current daily visits (mean of the last three
  days with visits, plus the last day) against the daily visits still
  needed to reach 100,000 in 30 days.
- **Growth** — log-linear slope of daily visits over the days the game
  actually had visits, and the share of day-to-day rises.
- **Faded-spike penalty** — a big day well before the snapshot (max
  daily before the last 3 days, relative to the current level) is a
  one-day spike, not growth. A recent high day is not penalised.
- **Staying power** — favorites share and average session length.
  Among fast growers, high favorites predict a much longer growth run.
- **Smoothness and pace** — scatter of log daily visits around their
  trend, and visits accumulated per day since release.

The snapshot sets the list length via platform drift (last 3 days vs.
first 3 days of daily visits, for all games and for established ones):

- Established games drifting down (ratio ≤ 0.92): a week where nothing
  breaks out — the answer is an empty list.
- Quiet week: 3 picks. Normal week: 6 picks.
- Viral week (established drift ≥ 1.20, or total drift ≥ 1.60): 10 picks.

Only games with a modelled breakout probability of at least 0.05 are
listed, most likely first.

## Results on the public examples

Scored with the kit's own checker
(`examples/reference/checker/pack/main.ts`):

| case | kind | score | bar 0.4 |
| --- | --- | --- | --- |
| ex1 | example | 1.000 | pass |
| p01–p03 | quiet | 0.296 / 0.296 / 0.765 | 1 of 3 |
| p04–p06 | normal | 0.342 / 0.494 / 0.390 | 1 of 3 |
| p07–p09 | viral | 0.646 / 0.864 / 0.620 | 3 of 3 |
| p10–p12 | no breakout | 1.000 / 1.000 / 1.000 | 3 of 3 |

8 of the 12 practice snapshots pass at the 0.4 bar (9 of 13 cases
including the example). Leave-one-snapshot-out validation of the same
model and policy also gives 8 of 12, so the result is not fitted to one
lucky week. Most remaining misses are games that were flat at the
snapshot and only started rising afterwards — nothing in the data shows
those coming.
