# Findings

What the data has shown so far, in order of confidence. Every claim below was
tested on free nflverse data, mostly the 2025 season walk-forward (each week
projected from prior weeks only) with 2023–24 and 2000–25 used where noted.
Updated through week 12 of the 2026 season.

## The headline, after week 9: the model has not beaten a season average

Every "validated" gain below was measured against a 3-game trailing average.
That was the wrong baseline. Against each player's plain season-to-date
average on the same sample:

| | Model MAE | Season-avg MAE | Model rank | Season-avg rank |
|---|---|---|---|---|
| 2025 walk-forward (2,204 player-weeks) | 5.85 | **5.79** | 0.38 | 0.38 |
| 2026 live, weeks 7–9 (503) | 5.65 | 5.64 | 0.41 | **0.42** |

The ridge over twelve usage features is a season average with ~0.1 points of
noise either way. The 3-game average is clearly worse than both (6.6 / 6.1).

Where the model does beat the season average (2025): stars with 15+ pts/g
(7.16 vs 7.47; the season average over-projects them by 2.0, the model is
unbiased, so the regression is right), hot and cold streaks (±5 vs season:
5.8 vs 6.0 and 6.1 vs 6.5), small samples of ≤5 games (5.41 vs 5.47), and
teammate-out weeks (6.76 vs 7.05, though the model over-shoots the boost by
2.2 pts). Where it is worse: low-volume players (over-projected by 0.6),
players with 10+ games (the average is already right), and big underdogs
(over-projected by 1.4; adding the spread removes the bias but not the MAE).

The "we regress stars too hard" worry from the ESPN comparisons does not hold
in aggregate: 2026 top-quartile RBs averaged 16.0 actual vs 17.9 projected and
19.9 season average; WRs 18.1 vs 16.9 vs 19.5; QBs 18.1 vs 17.5 vs 19.3. ESPN
won on individual players, not on a systematic lean.

Tested next (`src/situational.py`): season average + linear adjustments for
streak, star regression, spread, teammate-out and new starter. On 2025 none
beat the plain season average (RB 5.90–5.98 vs 5.85; WR 5.48–5.49 vs 5.51; TE
5.23–5.36 vs 5.16); on 2026 weeks 7–9 the differences were ±0.1–0.4 MAE and
±0.03 rank with no consistent direction. The subgroup gains above (stars,
streaks) do not survive being applied to everyone.

**Measured on the players that matter, the picture reverses.** The full-pool
averages above are dominated by role players, whose volatility the model
cannot and need not predict. Scored only on the top-N by season average (RB
24, WR 36, TE 12, QB 16) plus emerging players (trailing average ≥ 4 above
season, ranked top-N on trailing):

| Population | Model vs season avg, 2025 | 2026 wks 7–9 |
|---|---|---|
| Top QB | 6.71 vs 6.86 (full model 6.39) | 6.82 vs 6.98 |
| Top RB | 6.80 vs 6.89 | 6.62 vs 7.05 |
| Top TE | 6.10 vs 6.38 | 5.00 vs 5.49 |
| Top WR | 6.77 vs 6.60 | 6.36 vs 6.31 |
| Emerging (all pos, 2025) | rank 0.89 vs 0.77 (RB), 0.66 vs 0.37 (WR); QB 6.4 vs 8.1 | too few to score |
| Rest | season average wins everywhere | same |

Bias is the clearest signal: the season average over-projects top players by
0.8–1.7 points per game in both seasons and under-projects emerging players
by 1.4–2.4; the model is within ±0.5 on both. The 3-game average
over-projects emerging players by 5. So the model's value is exactly where
it should be — the top of the board and players moving onto it — and the
full-pool comparison hid it. `project.py` now scores its validation ladder on
this population and keeps the usage model as the mean at every position.

## Validated: these carry the projections

**Volume and role are the predictable core.** A player's recent touch/target
share, lead-back or lead-receiver status, and depth-chart vacancies are the
inputs that improve projections beyond a trailing average. Nothing about the
opponent improves volume prediction. (2025: 565 RB-weeks, 834 WR-weeks.)

**Teammate absences are the largest predictable volume event.** A back whose
backfield-mate (6+ carries/g) is Out gains ~4.4 touches vs a ~1-touch decline
otherwise. Same direction, smaller, for receivers.

**Extreme recent volume regresses.** Backs in the top 10% of trailing touches
lose ~4.5 touches the next week; receivers at the top lose ~2 targets. This is
sample noise around a true role, not coaching.

**Script sensitivity is player-specific and the strongest single modeling
variable.** Some backs lose half their share when their team trails (Bijan
Robinson: 45% → 25%); others don't. Computed per player from play-by-play.

**Offensive quality sets the size of the pie.** Lead backs on bottom-third
passing offenses score ~2 PPR/g less than those on top-third offenses on equal
carries, through fewer red-zone trips (CLE: 7 RZ plays/g, league 10) and worse
script. Holds even in close games.

**Pass-defense quality is a quarterback matchup, not a receiver matchup.**
Quarterbacks beat their own norm 66% of the time against the worst quarter of
pass defenses and 39% against the best. The effect is ~3 points of QB fantasy
output between extremes, mostly already in the Vegas line. Which receiver
collects it is not predictable (2025 DAL: top-2 opposing WRs +0.8 pts vs their
average; 7 of ~17 WR1s underperformed).

**The elite-defense effect is nonlinear and concentrated at the top.** On
passing points relative to each QB's own average (2024–25, 806 QB-games):
elite defenses −1.0, good −0.1, mid +0.3, bad +0.4. The best quarterbacks lose
the most to elite defenses (−3.1). Bad defenses don't lift anyone much.

**"Elite" must be defined on an absolute, era-adjusted scale.** Over 2000–25
(832 team-seasons) the top 5% of pass defenses are at ≤ −0.160 EPA/dropback
below league average; top 2% ≤ −0.205. By this standard 2024 and 2025 had zero
elite pass defenses; 2026 has one (Minnesota) entering week 9.

**Quarterback rushing is a matchup-proof floor.** Runners and pocket passers
throw for the same points (12.5 vs 12.8) and respond to matchups the same way;
runners add ~2.2 pts/g of rushing that is more predictable than passing
(r=0.34 vs 0.23). The QB model projects the two separately.

**Defenses' susceptibility to explosive runs is a stable trait; backs'
explosiveness mostly isn't.** Within-season stability: defense 0.46–0.52,
running back ~0 (0.23 year to year). The defense trait improves RB ceiling
(p90) projections and top-decile smash identification (34% → 38%) without
moving the mean. For elite backs vs the softest third of fronts: 14.6% vs
11.4% explosive rate, +1 YPC, ~+5 pts of p90.

**Receiver explosiveness is a stable trait of the offense/quarterback, not the
opponent.** Offense explosive-pass rate: 0.61 odd/even stability; defense
explosive-pass rate allowed: −0.07 half-to-half. Already captured by the
receiver's own air-yards profile.

**A quarterback change hurts pass catchers short-term regardless of who
replaces whom.** +2.6 pts over-projection in the 38 new-starter weeks of 2025;
a flag reduces it to +0.5. The new QB's stats don't predict the size.

**Shootouts come from two good offenses, not two bad defenses.** Games with
both offenses top-third: 28% reach 63+ (base 11%). Add close spread and no
elite defense: 33% reach 63+, 58% reach 56+, 83% go over the Vegas total,
+7.4 vs the line (12 games, 2023–25). Both-bad-defense games: no effect.

**Partial games must be weighted by snap share.** Weighting each trailing game
by offense snap share improved rank accuracy at every position on 2025.

**The projections are calibrated.** Across 171 players in week 7 2026, 80%
landed inside the 80% range (85/80/73/81% by position).

**Pedigree and prior-season efficiency separate "thrust into volume" from
"earned the role."** (2018–25 RB weekly data; validated as model inputs on
2024 and 2025 walk-forward.)

- Per touch, backs thrust into 12+ touches after averaging < 8 are as
  efficient as established starters (0.848 vs 0.852 PPR/touch, 4.88 vs 4.89
  yds/touch; 434 spike weeks). The pts/g gap is volume (16 vs 19 touches),
  not talent, *on average*.
- The average hides the split the question is about. In spike weeks: top-64
  picks 0.90–1.02 PPR/touch vs 0.80–0.86 for day-3 picks and UDFAs; backs
  with a high prior-career efficiency (shrunk, ≥ 0.87/touch) 0.94 vs 0.81 for
  the low third. Veterans (5+ years) with a low career rate: 0.73 — the
  journeyman case — vs 0.95 for veterans with a high one. Rookies have no
  career data, so draft capital carries it for them.
- After three straight 12+ touch weeks (64 events), everyone falls back
  (14.8 → 10.9 pts/g, 17.8 → 13.8 touches) as starters return or committees
  form. Top-64 picks hold their volume (16.1 touches, 14.1 pts/g); day-3 and
  undrafted backs don't (12.6–14.5 touches, 9.7–10.9 pts/g). Efficiency during
  the three weeks also predicts the next four: > 0.95 PPR/touch → 13.9 pts/g
  and 15.8 touches; < 0.75 → 9.5 and 12.9. Efficiency earns touches.
  Regression on the 64 events: +3.2 pts/g for a top-64 pick (p=0.05), +1.0
  pts/g per 0.1 PPR/touch during the run (p=0.003).
- As model inputs (draft pick, experience, prior-season PPR/opportunity shrunk
  with a 150-opportunity prior, prior opportunities/g), scored on top+emerging
  players: RB 6.38→6.29 (2024), 6.72→6.66 (2025); WR 6.57→6.54, 6.62→6.22; TE
  5.89→5.89, 5.84→5.70. Emerging RBs: over-projection bias −1.6→−0.9 (2024),
  −0.5→−0.15 (2025). No gain for QBs; not used there. With these inputs every
  position's model beats the season average on the top+emerging population.
- Snap share (last game, 3-game, trend) and share of team RB carries as
  model inputs: no gain for RB or WR on 2024/2025 (the snap-weighted trailing
  stats and touch/target shares already carry it; players whose snap share
  just jumped 12+ points are projected without bias by the existing model).
  Small gain for TEs (5.89→5.75, 5.70→5.65), adopted there. In the emergence
  study, snap share during the three-week run — level or slope — predicts
  nothing about the next four games (everyone's snap share settles to
  52–58%); efficiency per touch and draft capital are what predict retention.
  Route participation and targets per route are not available in-season from
  free sources.
- `src/comps.py` returns the ten closest historical comps (pedigree,
  experience, 3-week touches and efficiency) and their next-four-game line.

**Receiver role growth: air-yards share and pedigree predict who keeps an
expanded role; depth, end-zone targets and YAC don't.** (2019–25 play-by-play;
184 emergences = target share < 14% over the prior 8 games, then three
straight weeks ≥ 16%; and a broad regression on 11,734 receiver-weeks.)

- Base rate: during the three weeks 22% target share and 12.2 PPR/g; the next
  four games 17% and 9.1. Only 16% of emergences grow further. The role
  usually settles about halfway back.
- What predicts the next four games' share (R² 0.21): air-yards share during
  the run (+, t=3.7) *and* aDOT (−, t=3.5) together — i.e. at a given depth,
  the receiver who gets more of the team's intended yards keeps the role; a
  high aDOT with a modest air-yards share is a low-volume deep role that
  recedes. Experience (−, t=2.9): younger players keep growing. Top-64 pick:
  +1.1 share points in the emergence sample (n.s.) and +1.3 share points
  with t=12.7 in the all-weeks regression. Day-3/UDFA emergences: 7.4 PPR/g
  afterwards vs 9.3–10.1 for drafted receivers; 7% grew further.
- Not predictive of growth: deep-target rate, end-zone targets/g, YAC over
  expected, red-zone target share. EPA per target predicts share growth in
  the all-weeks regression (+0.5 share points per sd) but not within the
  emergence sample.
- `python src/comps.py 2026 --wr "Name"` gives the growth-model forecast
  (next-4 share and PPR/g) plus ten comps matched on pedigree, experience,
  target share, air-yards share and aDOT.

**Each defense's individual effect on quarterbacks is the matchup input that
works, applied structurally rather than learned.** `src/def_effect.py`
measures, for each defense and week, how every quarterback it has faced
played against it versus his own average in his other games (dropback-
weighted, 200-dropback prior, prior season fading with sample, zero for a new
coordinator). It is an individual number: Minnesota 2026 through week 9 is
−0.25 EPA/dropback raw (every QB it faced below his norm; −0.15 shrunk),
Tampa Bay −0.32 raw. In 2025 the quintiles are monotonic: QBs threw 1.4 pts
below their own average vs the toughest fifth and 2.3 above vs the softest.

Ridge regression learns this at about half strength (still +1.6 too high for
top QBs vs the toughest 15%), so it is applied as a fixed adjustment of 10
points per EPA/dropback of effect to the QB's passing projection and to every
pass catcher on that offense (the team effect passes through; which receiver
absorbs it is not predictable). Validated 2024+2025 on top+emerging: pass
catchers vs the toughest 15% of defenses were under-projected by 1.3–2.5 pts
(TE both years, RB/WR 2025); c=10 lowers MAE in 5 of 6 position-season cells
and on the 2025 ladder at every position (QB 6.88→6.64, WR 6.22→6.14, TE
5.70→5.48, RB 6.66→6.65). Minnesota now costs Green Bay's passing game 1.5
points per player; the profile behind it (73% blitz rate, 25% pressure, worst
short/intermediate CPOE allowed, −0.58 EPA in the red zone) is on the board.

**The injury, not the designation, predicts how an active player performs.**
Top-N players who played with a listed injury (2024–25, bias vs players with
nothing listed): illness −3.1 (n=30), calf −2.9 (16), wrist −2.3 (30),
hamstring −2.2 (59; WR −2.6), shoulder −1.7 (65; QB −2.4), concussion −1.6
(27), back −1.5 (29), knee −0.6 (114; QB −2.2, RB −2.0, WR +0.1), ankle 0.0
(108; RB −1.4, WR/QB +0.8); foot, hip and quad slightly positive. The
Questionable/Limited designation itself adds nothing once he plays (−0.01,
n=42), and practice participation adds little within the soft-tissue group
(DNP −0.9, limited −0.4, full −0.2). Applied as a structural adjustment,
shrunk by n/(n+30), with position-specific values where the split is clear.

**A sole substitute keeps most of the work; a first-week fill-in gets less.**
209 lead-back-out weeks, 2019–25 (lead ≥ 12 touches/g). The fill-in's touches:
first week and he was a backup 12.5; first week with an existing role 15.7;
lead already out and a committee 15.7; lead already out and the fill-in took
65%+ of snaps 17.6 (n=20; 14.8 PPR; 75% reach 15 touches; last week's touches
20.6 → 17.6, r=0.21). Rule: a "sole back" (lead Out, missed last game, 65%+
snaps) is projected from last game's usage × 0.85 rather than the 3-game blend.
Emmett Johnson week 11: 13.8 → 14.9 median.

**Returning players come back at 65–85% of their prior production.** First game
after missing 3+ weeks (2019–25, n=218, prior 4-game average ≥ 8 PPR): RB 80%
of prior points (87% of opportunities), WR 85%, TE 75%, QB 65%; 84% after 3–4
missed games, 65% after 5+. Only 30% match their prior average. Previously the
model dropped anyone absent more than three weeks (David Montgomery week 11
had no projection); returning players are now projected from pre-absence usage
with that discount and a "returning" flag. Missed games are counted, not
calendar weeks, so a bye doesn't lengthen the absence.

**An early exit is not a role change.** A player who leaves a game hurt shows a
tiny snap share for that game; `snap_last` (a TE input) now ignores a last
game under half the prior games' average. Bowers week 11: 19% snaps in week
10 (injured early) had cut his projection to 10.8; corrected, 14.7.

**Passing efficiency belongs in the quarterback inputs; an "elite passer
premium" beyond it does not exist in the data.** (Prompted by Brock Purdy,
week 11: 16.5 projected, 22.2 scored, in a 35–10 win. Through week 10 he was
2nd in EPA/dropback (+0.274), 2nd in success rate (54%), 1st in ANY/A (8.5),
3rd in TD rate, 3rd–4th in CPOE — and 6th in passing points per game, on 31
dropbacks a game against 39–40 for Burrow and Prescott. 4th in EPA/dropback
in 2025 as well.) Two things were wrong and one was not:

- The projection (median) for quarterbacks used a feature set with no
  efficiency metric at all; EPA/dropback and CPOE entered only the mean, and
  the passing ridge (alpha 60) regressed his 18.3 season passing average to
  14.1 before the Minnesota adjustment (−1.4) was applied. Over weeks 7–10
  the model had him at 22.2 against 23.0 actual; week 11 was the miss.
- Fix, tested on 2024 and 2025 walk-forward and 2026 weeks 7–11
  (`notebooks/qb_model_experiments.py`, 12 variants): walk-forward
  season-to-date EPA/dropback, success rate, ANY/A, passing points per
  dropback and dropbacks per game (100-dropback prior, prior season at half
  weight) as inputs to the passing mean and the median; passing alpha 60 → 20;
  QB models fit on 2024+2025 instead of 2025 alone. Top-16 + emerging QBs:
  2025 walk-forward 6.67 → 6.66 MAE (noise), rank 0.195 → 0.206; 2026 live
  6.47 → 6.42, rank 0.33 → 0.36. Doubling the training seasons alone raised
  2026 live rank for every variant (0.26 → 0.33). Gradient boosting (7.05 on
  2025) and a volume × efficiency two-stage model (best on 2025, worse with
  2024 added) were rejected as not robust. Week 11 re-projected with the new
  model (`results/board_2026_wk11_qb_v2.csv`): Purdy 16.5 → 17.3 (mean 15.4 →
  18.0), Burrow 20.9 → 21.8, Mahomes 18.3 → 20.2, Stroud 18.2 → 19.8, Goff
  15.3 → 14.4, Mayfield 14.9 → 12.8. The graded week 11 log keeps the
  pre-game numbers.
- What is *not* there: a premium for elite passers beyond their inputs.
  Pooled over 464 top-16 QB-weeks (2024 wf, 2025 wf, 2026 live) the model's
  bias by season-to-date efficiency quintile is zero (top quintile +0.1). By
  season the top-5 passers were under-projected 1.0 in 2024, *over*-projected
  1.4 in 2025, under-projected 1.3 in 2026 (top tercile +2.2 in 2026 weeks
  7–11, the Purdy/Burrow/Prescott/Stroud year). The residual slope on
  EPA/dropback is +10, −14 and +20 points per unit in the three seasons, none
  significant. A boost sized on 2026 would have cost accuracy in 2025.

**Two training seasons for backs and tight ends, not one.** (Week 15, 2026.)
The RB/WR/TE models were fit on 2025 alone while the QB models already used
2024 + 2025. Tested with the same walk-forward ladder on two held-out sets,
top-N + emerging players, ridge mean and quantile median (training pool ×
feature set × position, `notebooks/training_pool_experiment.py`):

| | 2025 walk-forward, wk 7–18 | 2026 live, wk 9–14 |
|---|---|---|
| RB, 2025 only | 6.65 MAE / 0.37 rank (median 6.60) | 7.14 / 0.33 (median 7.13) |
| RB, 2024 + 2025 | **6.43 / 0.43** (median 6.42) | **7.00 / 0.38** (median 7.01) |
| TE, 2025 only | 5.49 / 0.29 (median 5.39) | 4.76 / 0.42 (median 4.51) |
| TE, 2024 + 2025 | 5.50 / **0.37** (median 5.30) | 4.71 / **0.50** (median 4.49) |
| WR, 2025 only | 6.16 / 0.35 (median 6.07) | 6.39 / 0.38 (median 6.41) |
| WR, 2024 + 2025 | 6.21 / 0.37 (median 6.04) | 6.43 / 0.38 (median 6.42) |

Both tests agree: the second season is a clear gain for backs (−0.2 MAE,
+0.05 rank) and a rank gain for tight ends, and a small loss for receivers,
so RB, TE and QB now train on 2024 + 2025 and WR stays on 2025
(`TWO_SEASON_POS` in `project.py`). Adding the 2026 weeks already played
to the pool (walk-forward) was neutral for RB/WR/TE (within ±0.05 either
way) and helped only QB (6.96 → 6.77 live), where it is not yet used because
the within-season sample is small and the gain rests on 107 QB-weeks. A
post-hoc calibration layer was tested the same way and rejected: additive
shifts by position or usage label and a multiplicative scale, each fit on
the prior live weeks, all scored worse out of sample than the raw median
(5.71 → 5.74–5.93 pooled over weeks 11–14). The median's under-projection
of actual averages (−0.9 to −3.3 by usage label) is ordinary right-skew; it
is already the MAE-optimal point. Week 15 effect: RB medians moved ±1.0 on
average with no net shift (Barkley 12.4 → 8.8, Charbonnet 15.8 → 13.4,
Irving 12.2 → 14.5, Hubbard 15.4 → 17.1); TE medians rose 0.7 on average
(McBride 11.2 → 14.4, Kittle 10.2 → 13.1).

**The published depth chart is a real input for backs.** (Week 15, 2026.)
nflverse carries each team's depth chart (weekly rows through 2024,
timestamped snapshots from 2025); `src/depth_charts.py` takes the last
snapshot before each week's first kickoff and gives every skill player his
rank at his position (1 = starter; 4 = not listed), walk-forward, for
2023–2026 (`results/depth_charts_{season}.parquet`). Tested as an input on
2025 wf, 2024 wf and 2026 live (`notebooks/depth_chart_experiment.py`,
`results/depth_chart_experiment.csv`): for backs, rank alone improves the
median (6.36 → 6.31, 6.15 → 6.10, 6.74 → 6.71), the mean (6.35 → 6.35, 6.14
→ 6.09, 6.73 → 6.72) and the within-week rank (0.43 → 0.44, 0.35 → 0.37,
0.46 → 0.47) in every set — the chart knows about role changes before the
three-game window does. Assigning vacated volume by chart order instead of
trailing touches was better live and in 2024 but worse in 2025, so the
rank enters on its own. For receivers it was mixed (2025 and live better,
2024 worse, the mean worse in 2025) and for tight ends nil; not used there.
In the RB usage set as `dc_rank`; `run_daily.sh` rebuilds the chart table
every run.

**Quarterback–receiver reconciliation, for receivers.** (Week 15, 2026; the
"designed, not built" item in the known gaps.) Each team's projected
receiving points (WR + TE medians plus the receiving share of RB medians)
are compared with what its quarterback's passing projection supports,
through a map fit on the training seasons: actual team receiving PPR points
≈ 26 + 1.9 × the top passer's passing points. Two versions were tested on
2025 wf, 2024 wf and 2026 live (`notebooks/reconciliation_experiment.py`,
`results/reconciliation_experiment*.csv`). Scaling toward the target
directly is a level change (the factor averaged 1.20, because summed medians
sit below a target fit on means and on every receiver) and hurt every
position. Centring the ratio across the week's teams — pure redistribution —
and moving receivers a quarter of the way (`f = clip(1 + 0.25 (ratio − 1),
0.85, 1.15)`) helps receivers: WR median MAE 6.64 → 6.57 (2024), 6.07 → 6.02
(2025), 6.41 → 6.41 (live), rank 0.23 → 0.26 / 0.36 → 0.36 / 0.41 → 0.40.
RB (2024 worse, live better) and TE (2024 and live worse) were mixed and are
not touched. In `project.py` as `reconcile_receivers`, applied to WR
p10/p50/p90/mean; the factor is on the projections as `recon_f` (week 15:
SF 0.93, NYJ 0.93, LV 0.94 … WAS 1.10, IND 1.11).

**A third training season (2023) for quarterbacks and tight ends.** (Week
15, 2026.) Built 2023 end to end (raw data, traits, features; one-time step
in `run_daily.sh`) and tested as an additional training season on 2025 wf,
2024 wf and 2026 live (`notebooks/three_season_experiment.py`,
`results/three_season_experiment.csv`). QB: mean MAE 6.65 → 6.63, 6.63 →
6.48, 6.92 → 6.80, median 6.72 → 6.72, 6.58 → 6.50, 6.78 → 6.70, rank up in
all three (0.21 → 0.24, 0.31 → 0.34, 0.24 → 0.28). TE: median 5.30 → 5.25,
5.23 → 5.23, 4.50 → 4.47; with three seasons the ladder picks usage+env for
TEs (median better than usage by 0.01–0.02 in every set, rank a little
worse). RB (2025 mean worse, live worse) and WR (2025 worse, 2024 and live
better) were mixed and stay at two and one seasons. QB training rows 877 →
1,314, TE 881 → 1,285. In `project.py` as `THREE_SEASON_POS`.

**Vacated and returning volume, as numbers rather than a flag (backs only).**
(Week 15, 2026.) The under-projection ESPN exploited most was the back
stepping into a vacated role: Emmett Johnson (11.2 projected, 24.3), Chris
Rodriguez (7.1, 21.8), Corum (7.7, 28.5), Charbonnet (9.7, 26.5). The model
had one binary flag (`lead_back_out`) and a 3-game window that still carried
the absent starter's games. `src/role_volume.py` replaces the information
with three numbers derived from the feature table after overrides: the
trailing touches of newly-Out backs, weighted by the share of the window
they still occupy (a back out for two games frees a third of his volume; one
out for three frees nothing, the window already reflects it), assigned to the
first and second remaining backs by trailing touches (`vac_touch_1/2`), and
the mirror image, the trailing touches of a back returning this week weighted
by the share of the window he missed (`ret_touch`), which falls on every
remaining back. Tested on 2025 wf, 2024 wf (trained on 2025 + 2024 prior
weeks) and 2026 live wk 9–14, top-N + emerging
(`notebooks/role_volume_experiment.py`, `results/role_volume_experiment*.csv`):

| RB | 2025 wf | 2024 wf | 2026 live |
|---|---|---|---|
| base (flag only) | 6.43 / 0.434 | 6.29 / 0.330 | 7.00 / 0.376 |
| + vacated + returning | **6.40 / 0.440** | **6.26 / 0.333** | **6.92 / 0.407** |
| bias on backs with vacated volume | −0.8 → +0.3 (n=14) | −2.6 → −1.1 (n=19) | −2.6 → −1.3 (n=26) |

Three for three, so it is in the RB usage set. For receivers the target
version was better on 2025 (6.21 → 6.16), neutral on 2024 and worse on 2026
live (6.43 → 6.50, the receivers with vacated targets over-projected by a
point), and for tight ends it was noise, so WR/TE keep the flag only. Ridge
shrinkage was ruled out as the cause of the elite under-projection first:
alpha 1, 5, 20 and 50 score the same, gradient boosting is worse in all nine
position-season cells (`results/alpha_experiment.csv`), and the elite bias
is a 2026 pattern only (2025 unbiased, 2024 elite RBs *over*-projected +3.1).
Week 15: Javonte Williams 13.5 → 15.6 (Kendre Miller Out, 14.8 touches
freed), Irving 12.2 → 14.8, Emanuel Wilson 6.5 → 9.4; Emmett Johnson off the
board with Walker back.

**Share of the pie × size of the pie, for backs.** (Week 15, 2026.) A sweep
of candidate inputs added one at a time to the current sets and scored on
2024 wf, 2025 wf and 2026 live wk 11–14
(`notebooks/feature_sweep_experiment.py`, `results/feature_sweep_experiment.csv`):
last-game emphasis (snap share last game, snap trend, touches/targets last
game), volatility, experience, and products of a player's share with his
team's volume or the game's implied total. One family is a clear win for
backs: trailing touch share × implied team total and red-zone share ×
implied total — the linear model cannot form the product, and the
implied total alone is a weak input because it says nothing about who gets
the work. RB mean MAE 6.26 → 6.16 (2024), 6.40 → 6.35 (2025), 6.65 → 6.52
(live); median 6.23 → 6.17, 6.42 → 6.35, 6.70 → 6.45; rank up in all three.
The same products for receivers and tight ends were noise (±0.02), as were
expected touches (share × plays) and expected targets (share × dropbacks),
and every last-game input. In the RB usage set as `touch_share_x_total`,
`rz_share_x_total`.

**The returning-player discount was double-counting for backs and receivers.**
(Week 15, 2026.) The ladder never scores returning players (they are
excluded from the training and validation rows), so the 2019–25 discount
(RB 0.80, WR 0.85, TE 0.75, QB 0.65; 0.65 for 5+ games) had never been
tested *on top of the model*. On 2024 wf, 2025 wf and 2026 live pooled,
players back from 3–10 missed games with a prior season average ≥ 8
(`notebooks/return_discount_experiment.py`): after a 3–4 game absence the
undiscounted model prediction is best for backs (n=7: 5.6 MAE at 1.0 vs 6.6
at 0.80, bias −1.5 vs −3.9) and receivers (n=27: 7.1 vs 7.5, bias −1.3 vs
−3.5), about 0.9 for tight ends (n=8), and 0.65 remains right for
quarterbacks in every set (n=14: 7.1 vs 10.3 undiscounted). After 5+ games:
RB 0.9 (n=12), WR 0.8 (n=12), TE and QB 0.65. The reason is mechanical: the
model projects a returning player from his stale pre-absence window and
regresses it toward the position mean already; multiplying by 0.8 on top
took another 3–4 points off. Walker (week 13: 12.7 projected, 19.0 scored,
ESPN 18.4) and Montgomery (week 11: 6.5, scored 15.4, ESPN 13.7) were the
live cases. New factors: 3–4 missed RB 1.0, WR 1.0, TE 0.9, QB 0.65; 5+
missed RB 0.9, WR 0.8, TE 0.65, QB 0.65. Small samples; revisit with more
weeks.

**The quarterback median belongs on the split model's inputs.** (Week 15,
2026; a known gap since week 9.) The QB median had been fit on the
total-points "usage+env" set while the mean came from passing + rushing
sub-models with their own inputs, so the two could disagree by 3 points.
Fitting the median on the split inputs (passing features + environment +
pass-defense tail + rushing features, alpha 0.03) on 2025 wf, 2024 wf and
2026 live (`notebooks/qb_median_inputs_experiment.py`): 6.69 → 6.62, 6.56
→ 6.48, 6.69 → 6.69 MAE and rank 0.16 → 0.23, 0.32 → 0.37, 0.26 → 0.30.
Adopted; p10 and p90 stay on the total-points inputs (not tested).

**The quarterback median wanted a stronger L1 penalty.** (Week 15, 2026.) The
median (quantile) models had used alpha 0.01 at every position since they
were introduced, untuned. Alphas 0–0.1 on 2024 wf, 2025 wf and 2026 live
(`notebooks/quantile_alpha_experiment.py`): QB 0.03 beats 0.01 in every set
(6.57 vs 6.58, 6.68 vs 6.74, 6.66 vs 6.78), so it is now 0.03 for QBs; the
week-15 QB medians moved −1 to −2.6 for the top passers (Richardson 22.0 →
19.3, Burrow 21.9 → 19.7). Backs preferred no penalty on both walk-forwards
(−0.05) but not live (+0.05), not a clear margin at the time; re-tested
with the full week-15 RB inputs (`notebooks/rb_median_alpha_experiment.py`),
0.002 beats 0.01 in all three sets (6.10 → 6.08, 6.31 → 6.29, 6.707 → 6.702)
while 0 is still worse live, so RB is now 0.002. WR and TE stay at 0.01.

**ESPN's projections are now a stored benchmark.** (Week 15, 2026.) The API
behind fantasy.espn.com/football/players/projections
(`src/espn_bench.py`, PPR default league) returns every player's weekly
projection and actual for the current and previous season, including past
weeks' final pre-game projections, so the earlier weeks were graded against
ESPN after the fact and the ESPN column is filled above. Graded on our
logged boards (players with actuals and an ESPN projection > 0):

| Weeks | n | our median | our mean | ESPN | season avg |
|---|---|---|---|---|---|
| 9–14, boards as logged | 759 | 5.90 | 6.05 | 5.84 | — |
| 11–14, boards as logged | 585 | 5.72 | 5.82 | 5.66 | 6.07 |
| 11–14, re-projected with the week-15 model (two seasons, role volume) | 585 | 5.70 | 5.78 | 5.66 | 6.07 |
| 11–14, re-projected with the week-15 model (+ share × total, return factors) | 585 | 5.65 | 5.77 | 5.66 | 6.07 |
| 11–14, re-projected with the final week-15 model (third season for QB/TE, QB median on split inputs, WR reconciliation, RB depth chart) | 585 | **5.62** | 5.73 | 5.66 | 6.07 |

**Full-season head-to-head, 2025 walk-forward** (`notebooks/espn_head_to_head_2025.py`,
`results/espn_vs_model_2025_wf.csv`; ESPN's 2025 weekly projections come
from the same API). The final week-15 model, fit each week on 2024 + the 2025
weeks before it (WR on 2025 only), against ESPN's pre-game number, weeks 7–18:

| Population | n | our median | our mean | ESPN | season avg | closer than ESPN | weeks closer |
|---|---|---|---|---|---|---|---|
| top-N + emerging (ladder) | 1,184 | **6.01** | 6.12 | 6.22 | 6.44 | 54% | 11 of 12 |
| our top 20/30/30/20 by median (a board) | 1,200 | **6.12** | 6.21 | 6.24 | 6.39 | 52% | — |
| ESPN's top 20/30/30/20 | 1,200 | **6.22** | 6.27 | 6.36 | 6.52 | 52% | — |
| everyone with an ESPN projection | 2,167 | **5.47** | 5.56 | 5.50 | 5.75 | 52% | — |

By position (ladder): RB **6.18 vs 6.69**, QB **6.29 vs 6.40**, TE **5.20 vs
5.38**, WR **6.06 vs 6.11**. Paired bootstrap on the ladder population: mean
difference −0.21 points, 95% CI [−0.37, −0.04], P(ours better) = 0.99.
(Numbers for the final week-15 model: three training seasons for QB/TE, QB
median on split inputs, WR reconciliation, depth-chart rank for RB.) ESPN keeps a small edge on
within-week rank order (0.47 vs 0.45 ladder), i.e. we are better at the
level and they at the ordering, mostly at WR. Caveat: the 2025 walk-forward
was one of the three sets the week-15 changes had to improve on, so the
model is tuned to it in a weak sense (five accept/reject decisions, scored
on MAE against our own baseline, never against ESPN); ESPN's number was
never used in any selection.

**2024 walk-forward, same test** (`notebooks/espn_head_to_head_2024.py`,
`results/espn_vs_model_2024_wf.csv`; model fit on 2025 + the 2024 weeks before
each target week, WR on 2024 prior weeks only; `features_2024` rebuilt with
the current pipeline first, which changed nothing): **ESPN is ahead.** Ladder
population n=1,187: our median 6.23 vs ESPN 6.15 (season average 6.37),
closer than ESPN on 48% of players, ahead in 5 of 12 weeks, bootstrap
P(ours better) = 0.13 with the final model (6.23 vs 6.15, 95% CI [−0.06,
+0.24]; it was 6.30 and P = 0.02 before the QB-median, WR-reconciliation
and depth-chart changes). Every position: QB
6.48 vs 6.38, RB 6.10 vs 6.05, TE 5.21 vs 5.10, WR 6.56 vs 6.47. Inputs are
comparable across the two seasons (injury statuses, snaps, lines), so this
is a real result, not a data gap: in 2024 our model beat the season
average by only 0.07 where in 2025 it beat it by 0.39. Three-season
summary against ESPN, median MAE, final model: 2024 −0.08 (worse, not
significant), 2025 +0.21 (better, P = 0.99), 2026 weeks 11–14 +0.04 (P =
0.63), about 2,950 player-weeks in all — ahead on balance, but not yet
beyond doubt. The weekly head-to-head from week 15 on is the test
that matters; the 2024 gap (QB and WR especially) is the next thing to
understand, and a third training season (2023) is the obvious experiment.

By position (11–14, final model): QB 6.32 vs ESPN 6.65, TE 4.24 vs 4.24,
WR 5.83 vs 5.79, RB 5.64 vs 5.61. The median is closer than ESPN on 51% of
players, 0.04 better overall (5.62 vs 5.66, P(ours better) = 0.63) on 585
player-weeks. The live set was one of the three
selection criteria for the week-15 changes, so this number carries some
selection optimism; the 2024 and 2025 walk-forwards are the clean tests,
and week 15 onward is the real one. The
remaining deficit is concentrated where our median sits 6+ points under
ESPN's (16 cases: actual 20.4, ours 10.1, ESPN 17.6): elite backs and
receivers in a season where the stars have out-scored their usage, plus
the returning-starter weeks (Walker wk 13: 12.7 vs 18.4, scored 19.0;
Montgomery wk 11: 6.5 vs 13.7, scored 15.4) where the return discount and a
stale trailing window stack. Where we win: quarterbacks every week, and
players ESPN zeroed on stale injury news who played. ESPN's zeros are also
a useful Friday signal: for week 15 it has Irving, Lawrence, Judkins,
Waller, Abdullah and McCord (job open, Willis on IR) at 0 before any
designation. `run_daily.sh` now pulls the file and fills the `espn` column
on the board each evening, so the Monday grading compares directly.

**Live head-to-head vs ESPN, weeks 15+** (the clean test: nothing in the model
was tuned on these weeks; board players with actuals and an ESPN projection
> 0; the board as last written before each player's game):

| Week | n | our median | our mean | ESPN | season avg | closer than ESPN | P(ours better) |
|---|---|---|---|---|---|---|---|
| 15 | 153 | 5.92 | 5.89 | 5.90 | 6.05 | 46% | 0.45 |
| 16 | 151 | **5.46** | 5.69 | 5.69 | 5.90 | 54% | 0.87 |
| 15–16 pooled | 304 | **5.69** | 5.79 | 5.80 | 5.98 | 50% | 0.77 |

Week 15 by position: QB 6.70 vs 7.00, TE 4.75 vs 4.89, WR 6.40 vs 6.53 (all
ours), RB 5.30 vs 4.71 (ESPN). Biggest disagreements where ESPN was right:
Stevenson 7.2 vs 13.6 (scored 16.4), Walker 17.8 vs 22.6 (24.8), Evans 9.4
vs 14.4 (15.6), Willis 7.2 vs 13.8 (12.2); where we were right: Golden 10.8
vs 18.0 (8.4), Tate 11.5 vs 16.8 (5.1), Mahomes 13.3 vs 18.2 (6.5),
Concepcion 7.7 vs 12.7 (5.6). The Stevenson miss was traced: NE's implied
total at KC was 13.5, below 99% of training rows, and the share × implied
total inputs extrapolated (they cost him 2.1 points; the plain touch-share
coefficient goes negative in their presence). Clipping the total to the
training range (15–30, 16–29, 17–28) was tested on 2024 wf, 2025 wf and 2026
live incl. week 15 (`notebooks/share_x_total_clip_experiment.py`): every
variant is slightly worse everywhere (≤ 0.02), and backs with implied totals
under 16 are not systematically under-projected with the current inputs
(bias −0.3 / −1.1 / −0.6, n = 17 / 35 / 15), so nothing changed; one miss,
not a flaw.

Week 16 by position: QB **4.69 vs 5.37**, WR **5.79 vs 6.08** (ours); RB 6.16
vs 5.84, TE 4.43 vs 4.90 (ESPN). Biggest miss: Chris Rodriguez (JAX) 12.5 vs
ESPN 1.8, scored 0.3 — Dobbins was Out, and the vacated-volume rule gave the
second share to the second back *who played last week*, skipping Abdullah
(back from a one-game absence, more trailing touches). Counting returning
backs as available was tested on 2024 wf, 2025 wf and 2026 live incl. weeks
15–16 (`notebooks/role_volume_returning_experiment.py`): it fixes the
subgroup (vacated-volume backs' MAE 5.58 → 5.28 and 5.14 → 4.96) but is
slightly worse overall on both walk-forwards (+0.01 median, +0.02 mean) and
flat live, so it was not adopted. Also visible in week 16: ESPN zeroes
players on news we lack (Rodriguez 1.8, Abdullah 0.0 — the latter played and
scored 7.7), so a zero is a prompt to check the news, not a verdict.

## Tested and rejected: these don't improve weekly projections

- Team-level line metrics (adjusted line yards, stuff rate, sack rate,
  opponent-adjusted) for RB projections: no gain, slightly negative.
- Defensive box tendency × offense light-box sensitivity: no gain.
- "Defense vs position" fantasy points allowed: TE and RB versions don't
  repeat within a season (0.17, −0.02); the WR version is weak (0.44) and
  worth ~+0.8 pts in real-time use with no increase in smash rate.
- Explosive-pass susceptibility of defenses for receivers: no gain.
- Receiver target-profile features from play-by-play (season-to-date deep-
  target rate, end-zone targets/g, red-zone target share, middle-of-field and
  short rates, YAC per reception, YAC over expected): no gain for WR or TE on
  2024/2025, slightly worse in every combination. Air-yards share and aDOT
  already carry what matters. Route alignment and route depth for untargeted
  routes are not in free in-season data.
- Opponent's offensive strength as a volume input (the "forced aggression"
  idea): r=+0.05, no gain. Teams throw more against good offenses only via
  script, which the spread already carries.
- Quarterback traits (level, efficiency, explosiveness) as receiver inputs: no
  gain. The receiver's own trailing stats already carry them.
- QB quality × defense interaction in the QB model: not significant; made the
  model slightly worse.
- Quarterback rating systems as inputs (2024+2025, top+emerging): ESPN QBR
  (season-to-date, play-weighted) adds nothing over the QB's own EPA/dropback,
  swapped in or added; passer rating, NGS aggressiveness, time to throw and
  intended air yards: nothing. **CPOE** (Next Gen Stats, attempt-weighted) is
  the one rating that helps: passing MAE 5.95→5.93 (2024), 5.99→5.94 (2025);
  adopted. Success rate is the single best trailing predictor of next-game
  passing points (r 0.29/0.26 vs EPA 0.25/0.19 and QBR 0.18/0.22), confirming
  that repeatability beats magnitude, but adds nothing once the model's other
  inputs are present.
- Throw quality / depth of target as QB inputs (week 12, 2026, prompted by
  Bo Nix: 30th of 31 in intended air yards, 37.5% completion past 10 air
  yards; `notebooks/qb_throw_quality_test.py`): walk-forward NGS intended
  air yards, completed air yards, aggressiveness; play-by-play 10+ air-yard
  completion rate and CPOE, behind-the-line rate and 10+ rate. Added singly
  or together to the passing model and to the median's input set, scored on
  2025 walk-forward (219 QB-weeks), 2024 walk-forward (222) and 2026 live
  weeks 7–12 (62), top-16 + emerging. Nothing qualifies: intended air yards
  alone 6.72/6.58/6.36 MAE vs 6.71/6.56/6.36 current; all seven 6.78/6.68/6.41.
  The inputs correlate 0.6–0.7 with the EPA, CPOE and ANY/A already in the
  model and 0.00–0.04 with its residuals: they describe the same passers it
  already grades low. In-sample, deeper intended air yards is worth +0.4
  passing pts per SD, but it adds no out-of-sample accuracy. Median or
  trimmed season rushing points in place of the mean (one long run carrying
  the number): 6.62 vs 6.64 pooled, driven by 2026 live only, tied on 2025,
  worse on 2024; below the 0.02 bar. Nix's over-projection (17.8 projected
  vs 13.7 actual over four 2026 weeks) comes from volume and game
  environment, not depth of target; the usage label is the right flag.
- Coaching tendencies as a predictor of target/carry distribution: the
  distribution stays with the roster, not the coach. Coaches who moved teams
  showed negative carryover on RB1/WR1 shares. Pass rate and TE usage are the
  two things that travel with a coach.
- Coaches adjusting run/pass or target distribution to the opponent: ~1 play
  per game. Scheme is identity; game-planning happens inside the play calls.
- Explosive runs by the back's own history: a back's prior explosive rate
  correlates +0.01 with his next-week rate.
- Early trailing (7+ in the first half) from pregame tendencies: spread alone
  AUC 0.63; adding first-half tendencies made it worse.

- Receiver inputs, week 15 2026, each tested on 2024 wf, 2025 wf and 2026 live
  (`results/feature_sweep_experiment_pass.csv`, `results/ngs_receiving_experiment.csv`):
  target share × team pass EPA, × the quarterback's efficiency, × pass success
  rate, × new-starter flag, × the opponent's QB effect, × pressure rate; air-yards
  share × implied total; expected targets (share × dropbacks); and walk-forward
  Next Gen Stats receiving quality (average separation, cushion, YAC above
  expectation, catch rate, intended air yards; target-weighted, prior season at
  half weight, 30-target prior). None moved the WR or TE median by more than
  0.03 in any set; the WR quantile model gives them zero weight. For
  quarterbacks, attempts × efficiency and dropbacks × implied total were also
  neutral. The receiver models are at a local optimum for products of the
  inputs they already have; the remaining 2026 WR gap to ESPN (0.09) is the
  elite-receiver season effect noted above.

- Within-season bias correction, per position (week 15 2026; 2024 and 2025
  walk-forwards, shift = mean(actual − median) over the season's prior weeks,
  shrunk n/(n+K), scored weeks 10–18): hurts RB, TE and QB in both seasons
  (the median is already the MAE-optimal point), and for receivers helps 2024
  (6.73 → 6.65) but hurts 2025 (6.33 → 6.40). Rejected. The WR gap to ESPN is
  in within-week ordering (rank 0.23 vs 0.29 in 2024, 0.36 vs 0.43 in 2025),
  not level, which points at information we do not have (depth-chart and
  injury-driven target redistribution, matchup) rather than calibration.

- Size of the structural defense adjustment and current-season row weighting
  (week 15 2026; `notebooks/defc_weight_experiment.py`): DEF_C of 5 or 15
  instead of 10 changes every position's median by at most 0.03 with mixed
  signs across the three sets, so 10 stays; weighting the test season's own
  prior weeks 2× or 3× in training is flat to worse (RB 2025 6.36 → 6.36/6.39,
  WR 2025 mean 6.16 → 6.24/6.28, QB mixed). Rejected.
- QB–receiver reconciliation for RB and TE, and the uncentred version for all
  positions (week 15 2026; `notebooks/reconciliation_experiment.py`): the
  uncentred scaling is a level change (factor ≈ 1.20) and hurts everywhere;
  centred, it helps WR (adopted) but is mixed for RB (2024 worse, live
  better) and worse for TE in two of three sets.

- A coming-off-the-bye flag (week 15 2026; `notebooks/bye_flag_experiment.py`):
  mixed and within noise at every position on 2024 wf, 2025 wf and 2026 live
  (RB −0.01/−0.01/+0.02, WR 0/+0.02/0, TE −0.01/+0.03/+0.02, QB 0/0/0 on the
  median). Rejected; the implied total already carries whatever rest is worth.

## Live results, 2026

| Week | Set | Our MAE | ESPN MAE | Notes |
|---|---|---|---|---|
| 7 | 7 tracked players | 5.3 (mean) | 6.1 | Closest on 5/7; regression won (6/7 under all projections) |
| 7 | 171 all positions | beat naive & season avg at every position | — | 80% range coverage 80% |
| 8 TNF | 9 GB/CAR players | 5.5 | 5.6 | 15/16 in range; ESPN "Shaky" WRs scored 55.5 combined |
| 8 | 15 QBs | 7.6 | **7.0** | ESPN closer on 8/15; our regression on top QBs too heavy |
| 8 MNF | CHI/SEA | all in range | — | Narrative wrong (possession), numbers fine |
| 9 | 83 board players (BUF/MIN pending) | 6.2 (mean), 6.0 (median) | 6.05 (API, graded week 15) | Season average 5.9 beat the model; naive 7.1. Coverage 86%. TE rank 0.75, QB 0.28 |
| 9 | 7 roster players | 4.6 | **4.0** | ESPN higher on Bowers/Coleman/Collins and right each time |
| 9 | 14 game winners | 14/14 | Vegas 13/14 |
| 10 | 91 board players (LAC/BAL pending) | 7.4 (mean), 7.0 (median) | 6.80 (API, graded week 15) | Season average 7.0; high-scoring week (SF–DAL 46–40). Coverage 75%. Usage labels: "elite/high" utilization beat projection by +1.2/+2.2, "mid/low" fell short by −1.8/−1.6 |
| 10 | 13 game winners | 9/13 | Vegas 9/13 | Same picks as the market; missed NYG, GB, NO, HOU | EPA-margin + starter check; only GB@NE differed from the closing line |
| 11 | 144 board players (final, incl. CIN/WAS; 5 DNPs excluded: Bowers, Klubnik, Estime, Lambert-Smith, Gadsden) | 5.38 (mean), 5.06 (median) | 5.13 (143) (API, graded week 15) | Season average 5.46, naive 6.23; median beat the season average at QB (5.00 vs 6.07), RB (5.22 vs 5.57), WR (4.95 vs 5.42), lost at TE (5.13 vs 4.71). Coverage 85% (QB 96, RB 82, TE 82, WR 83). Rank: RB 0.64, WR 0.49, QB 0.41, TE 0.10. Bias vs median +0.7 to +1.5 at every utilization label (mean −0.8 elite, ±0.3 otherwise). Flags: soft run D 1/13 p90 hits (Coleman 34.9), 5/13 beat p50; emerging 4/11 beat projection (Coleman +23, E. Johnson +9, Mendoza +11, Hill +12; Nix, Lemon, Skattebo, Allgeier short); sole-sub Johnson 15.0 → 24.3; returning Montgomery 10.2 → 15.4, Evans 8.1 → 22.9, Smith 9.7 → 9.1. No extreme-weather flags. Starter miss: Klubnik projected for NYJ, Geno Smith started (19.4). MNF: Chase 19.6 → 8.1, A. Williams 6.3 → 21.2 (WAS 22–20) |
| 11 | 13 game winners (final) | 9/13 | Vegas 9/13 | Same picks as the market; missed JAX (NYG won), LAC (NYJ won), PIT (PHI won), CIN (WAS won 22–20 on MNF) |
| 12 | 150 board players (final, incl. CAR/TB; Higgins, Flournoy DNP excluded) | 6.28 (mean), 6.22 (median) | 6.13 (API, graded week 15) | Season average 6.43, naive 7.02; median beat the season average at QB (5.57 vs 7.14), WR (5.47 vs 5.76), TE (4.63 vs 5.07), lost at RB (8.70 vs 7.70) in a huge RB week (Gibbs 48.2, Hubbard 44.0, Stevenson 42.0, J. Williams 33.3, Taylor 32.9, Irving 29.7, Corum 28.5). Coverage 77% (QB 75, RB 72, WR 83, TE 75). Rank: WR 0.51, QB 0.36, RB 0.35, TE 0.35. Bias (median − actual): elite −4.8, high −3.1, low −1.5, mid +0.2, QB +1.6; mean −3.4 elite, +1.7 mid, +1.6 QB. Flags: soft run D 2/14 p90 hits (Taylor 32.9, Irving 29.7), 6/14 beat p50 (Barkley 0.7 on a stinger, Hall 2.3, Kamara 2.3); emerging 6/10 beat projection (Corum +21, Ward +12, E. Johnson +10, Pollard +3, Hurst +2, Mendoza +0.4; Skattebo, McConkey, Moore, Gainwell short). No extreme-weather flags, no returning/sole-sub players. Biggest misses: Stevenson 8.6 → 42.0, D. Smith 12.4 → 43.0, Hubbard 12.6 → 44.0, Gibbs 22.5 → 48.2, Coker 6.7 → 28.2, Chase 17.8 → 2.5, Milton 15.7 → 30.7, J. Johnson (ARI) 12.6 → −1.2. MNF: six of ten CAR/TB board players cleared p90 against a TB defense rated best in the league on QB effect |
| 12 | 16 game winners (final) | 11/16 | Vegas 11/16 | Same picks as the market; missed DAL (PHI won 39–38 with Milton starting), DEN (PIT 27–5, Rudolph's first start), SEA (SF 20–17, Mac Jones' first start), CLE (LV won 16–13 in the rain), TB (CAR won 38–20 outright on MNF) |
| 13 | 144 board players (final, incl. DAL/SEA; N. Harris, Higgins, Ridley, Sutton, Horton DNP excluded) | 5.63 (mean), 5.57 (median) | 5.60 (API, graded week 15) | Season average 6.05, naive 6.82; median beat the season average at every position: QB (6.78 vs 7.95), RB (4.56 vs 5.28), WR (6.59 vs 6.76), TE (3.57 vs 3.70). Coverage 83% (QB 84, RB 87, TE 88, WR 77). Rank: TE 0.41, RB 0.38, WR 0.23, QB 0.07. Bias (median − actual): mid −2.1, low −1.9, elite −1.8, high −1.5, QB +0.3 (mean −0.6 elite, −0.2 to −0.6 otherwise, QB +0.1) — the median under-projected every skill label for the second straight week. Flags: soft run D 1/13 p90 hits (Charbonnet 26.5), 7/13 beat p50 (McCaffrey 24.8, A. Jones 16.8, Wilson 11.2; Rodriguez 3.2, Abdullah 8.9); emerging 12/20 beat projection (Odunze +20, Ward +12, Concepcion +12, DeVito +10, Sanders +7, Stevenson +5, Croskey-Merritt +4; Hampton −7, Rodriguez −9, Herbert −5, E. Johnson −4); returning Walker 12.4 → 19.0, Wilson 7.0 → 11.2, Addison 6.7 → 6.1. No extreme-weather flags, no sole-sub players. Injury exits: Daniels 17.8 → 0.4 (ankle, 1st quarter), Penix 16.2 → 0.0 (shoulder, one drive). Biggest misses: Jefferson 14.7 → 40.9, Bryant 7.4 → 31.5, Odunze 9.6 → 29.9, Tate 11.5 → 30.7, K. Allen 5.0 → 22.9, Charbonnet 11.0 → 26.5, Allgeier 7.4 → 21.8, Chase 15.2 → 29.2, Smith-Njigba 19.0 → 5.2, Golden 12.1 → 25.6, Darnold 19.4 → 6.3; 15 cleared p90, 10 under p10. MNF (SEA 36–10): Charbonnet 11.0 → 26.5 and Barner 8.5 → 16.6 cleared p90, Smith-Njigba 19.0 → 5.2 and Darnold 19.4 → 6.3 (14 attempts) fell under p10, Lamb 15.2 → 20.9, Pickens 12.3 → 5.3, Prescott 15.3 → 7.8, J. Williams 13.1 → 7.6 |
| 13 | 14 game winners (final) | 8/14 | Vegas 8/14 | Differed from the market twice: KC@LA (took KC +1.5, won 17–10) and JAX@CHI (took JAX +3 on the EPA margin, CHI won 27–9). Both missed CIN (CLE 27–10), WAS (Daniels hurt, TEN 27–20), PHI (ARI 39–38), BUF (NE 26–24, DeVito), HOU (PIT 13–10 in the rain). Four of five shared misses were favorites of 2.5–8.5 losing outright. DAL@SEA: SEA 36–10 on MNF (pick correct) |
| 14 | 148 board players (final, incl. PIT@JAX; Demercado, Rodriguez, Dike, T. Harris, Godwin, Waller DNP excluded) | 5.98 (mean), 6.00 (median) | 5.74 (API, graded week 15) | Season average 6.31, naive 6.54; median beat the season average at QB (7.59 vs 9.14), RB (5.38 vs 5.77), TE (3.68 vs 3.88), lost at WR (6.50 vs 6.15). Coverage 76% (QB 63, RB 84, TE 87, WR 72): 27 cleared p90, 9 under p10 — a high-scoring week (BUF 40–37 GB, CAR 52–35 NO, LAC 41–18 LV). Rank: TE 0.74, RB 0.44, WR 0.43, QB 0.21 (all positions 0.48). Bias (median − actual): elite −5.9, QB −2.7, mid −2.3, high −1.4, low +1.2 (mean −4.6 elite, −3.1 QB, +2.2 low) — third straight week the median under-projected elite usage. Flags: soft run D 0/13 p90 hits, 5/13 beat p50 (Charbonnet 16.9, Monangai 16.2, Sampson 16.1, Harvey 15.1, Etienne 14.9; Barkley 6.1, E. Johnson 0.4, Estime 0.8); emerging 11/20 beat projection (Hurst +20, Rattler +16, London +15, Mayfield +13, Tate +12, Richardson +10; E. Johnson −9, DeVito −9, Barkley −8, Abdullah −6). No extreme-weather flags (CLE, CIN and JAX played in steady light rain, all under the bar), no sole-sub players; returning Jordan 6.9 → 6.6, Cooper 8.0 → 4.9. QBs: 12 of 30 beat the median by 4+ (Herbert 14.2 → 32.6, Rattler 14.4 → 30.9, Allen 19.1 → 35.1, Darnold 15.0 → 29.4, Love 15.4 → 29.3, McCord 5.0 → 18.1) against Milton 15.0 → 2.0 (pulled), Cousins 16.5 → 4.5, DeVito 11.8 → 2.8, Lawrence 15.6 → 7.2. Biggest misses: Smith-Njigba 16.5 → 42.1, Hubbard 14.2 → 39.5, Hurst 5.2 → 25.5, J. Williams 11.7 → 31.5, Johnston 6.5 → 24.6, D. Smith 15.1 → 0.0. MNF (JAX 27–9): Meyers 8.3 → 23.8 cleared p90 (9-88-1 on 12 targets), Lawrence 15.6 → 7.2 (175 yds; the win came from the run game and defense), Tuten 10.1 → 13.9, Metcalf 7.0 → 12.1, Freiermuth 7.4 → 9.2, Warren 9.8 → 9.4, Rudolph 9.3 → 7.8, Abdullah 5.7 → 0.0 (no touches; Dobbins 10.7 in his debut was not on the board) |
| 14 | 15 game winners (final) | 10/15 | Vegas 10/15 | Same picks as the market all week; missed BAL (TB 33–32), PHI (IND 27–0), HOU (WAS 22–19 OT), LV (LAC 41–18), KC (CIN 30–20 in the rain) — all five favorites of 2.5–3 losing outright, four at home. BUF@GB: BUF 40–37 on SNF (pick correct). PIT@JAX: JAX 27–9 on MNF (pick correct; JAX −6.5 covered) |
| 15 | 153 board players (final, incl. NE@KC; Gordon II, T. Harris DNP excluded) | 5.89 (mean), 5.92 (median) | 5.90 (API) | Season average 6.05, naive 6.62; median beat the season average at QB (6.70 vs 7.30), WR (6.40 vs 6.93), TE (4.75 vs 5.02), lost at RB (5.30 vs 4.36). Coverage 82% (RB 92, TE 92, WR 76, QB 71): 15 cleared p90, 13 under p10. Rank: RB 0.50, QB 0.39, WR 0.33, TE 0.26 (all positions 0.41). Bias (median − actual): QB −1.8, high −1.7, low −1.4, mid −1.4, elite −1.0 (mean: elite +0.6, QB −1.8, otherwise −0.3 to −0.5) — fourth straight week the median under-projected every skill label. Flags: soft run D 0/14 p90 hits, 8/14 beat p50 (Gibbs 30.2, Hubbard 26.0, Corum 23.4, Skattebo 19.2; Croskey-Merritt 1.4, Perine 3.6, Allgeier 6.4); emerging 14/25 beat projection (Shakir +15, Dalton +13, Wallace +11, Bryant +11, Stevenson +9, DeVito +9, Harrison +8, Tremble +8, Herbert +7; Mayfield −14, Slovis −11, Charbonnet −10, Meyers −10, Sanders −8, Tate −6). No extreme-weather flags (KC 15 mph sustained, under the bar), no sole-sub players; returning Willis 7.2 → 12.2 (×0.65 after 5 missed), Washington 9.1 → 8.3. QBs split wide: 9 of 31 beat the median by 7+ (Mendoza 13.4 → 28.0, C. Williams 18.5 → 32.5, Milton 9.7 → 22.8, Young 17.5 → 30.5, Dalton 11.8 → 24.3, Prescott 15.9 → 28.0, Allen 21.6 → 32.5, DeVito 7.8 → 16.4, Love 19.2 → 27.3) against Mayfield 17.4 → 3.9, Slovis 13.8 → 2.7 (hurt, Beck finished), Sanders 12.2 → 4.5, Goff 14.0 → 6.6, Brissett 12.4 → 5.3, Mahomes 13.3 → 6.5, Stroud 14.8 → 8.9. Injury exits: London 13.0 → 0.0 (concussion), St. Brown 14.8 → 6.4, Tate 11.5 → 5.1 (ankle), Meyers 9.7 → 0.0. Biggest misses: D. Moore 8.6 → 29.3, McMillan 14.1 → 34.1, Shakir 10.4 → 25.0, Addison 9.1 → 23.6, Ayomanor 5.7 → 19.0, Lamb 16.4 → 4.1, Charbonnet 17.5 → 7.7. SNF (DET 27–24): Gibbs 20.4 → 30.2 and Addison 9.1 → 23.6 cleared p90, Goff 14.0 → 6.6 and St. Brown 14.8 → 6.4 under p10, Jefferson 16.3 → 19.4, Hockenson 11.2 → 15.2, Cousins 16.8 → 18.8. MNF (NE 23–20 KC, 15 mph wind): all ten in range; Mahomes 13.3 → 6.5 (13/27, 109 yds), Rice 8.6 → 2.7, Downs 6.6 → 1.6, E. Johnson 9.3 → 1.9 as KC ran through Walker 17.8 → 24.8 (25-113-2); NE's cheap side hit — DeVito 7.8 → 16.4, Stevenson 7.2 → 16.4 (27 touches with Henderson not activated), Henry 6.2 → 15.0; Kelce 11.3 → 11.2, Doubs 5.4 → 5.7; Raridon 16.5 was not on the board |
| 15 | 16 game winners (final) | 7/16 | Vegas 9/16 | Against the market twice on the last-4 EPA margins, CLE@NYG (CLE; NYG won 21–13) and IND@TEN (IND; TEN won 20–14), both wrong. Shared misses: CIN (CAR 45–20), HOU (JAX 16–10), PIT (13–13 tie, scored as a miss), TB (NO 32–20), WAS (ATL 22–21), MIN (DET 27–24 on SNF, after the line moved from −4.5 toward DET), KC (NE 23–20 on MNF as a 10.5-point favorite: Mahomes 109 yards passing in the wind, DeVito 255 and 2 TDs). Seven of the market's misses were favorites of 1.5–10.5 losing outright or tying; the week's worst pick record of the season |
| 16 | 151 board players (final, incl. NYG@DET; Bech, Hollins, Raridon DNP excluded) | 5.69 (mean), 5.46 (median) | 5.69 (API) | Season average 5.90, naive 6.04; median beat the season average at every position: QB (4.69 vs 5.38), RB (6.16 vs 6.73), WR (5.79 vs 6.10), TE (4.43 vs 4.63), and beat ESPN at QB (5.37), WR (6.08) and TE (4.90), lost at RB (5.84); the mean tied ESPN (5.690 vs 5.694). Coverage 79% (QB 90, RB 78, TE 78, WR 76): 14 cleared p90, 17 under p10. Rank: QB 0.47, TE 0.43, WR 0.41, RB 0.12 (all positions 0.36). Bias (median − actual): QB +3.0, low −2.4, elite −1.1, mid −0.5, high −0.4 (mean: QB +3.2, high +0.8, mid +0.8, elite +0.5, low −0.9; ESPN +1.3, QB +4.0) — the first week in five the median over-projected a label, and it was the quarterbacks in a dead QB week (Purdy 17.6 → 2.6, Beck 11.1 → 0.0, DeVito 13.6 → 2.0, Stafford 9.8 → 3.6, Willis 14.2 → 5.3, Geno Smith 14.0 → 5.4 (knee, 1st quarter), Ward 19.3 → 8.5, C. Williams 16.4 → 7.4, Mendoza 19.8 → 11.2, Goff 17.9 → 13.0; only Allen 22.1 → 26.1, Rattler 19.3 → 24.5 and Stroud 9.9 → 14.1 beat the median by 4+; 19 of 30 QBs under the median). Flags: soft run D 3/13 p90 hits (Perine 31.6, Tucker 21.9, Croskey-Merritt 21.2), 5/13 beat p50 (Gibbs 25.2 → 24.4 just short; Henry 0.4, Rodriguez 0.3, Warren 4.1, Jacobs 5.6); emerging 17/27 beat projection (Bryant +16, A. Williams +14, Shakir +13, Tucker +10, Johnston +7, Allgeier +7, Rattler +5; Rodriguez −12, DeVito −12, Tremble −8, Restrepo −5, Ayomanor −5). Extreme-weather flag at PHI (steady rain, HOU 17–13): six of seven HOU/PHI board players in range (Stroud 9.9 → 14.1, McKee 4.2 → 5.3, D. Smith 8.0 → 7.4, Collins 7.4 → 4.3, Marks 10.4 → 9.9, Bigsby 7.4 → 13.7), Harrison 6.1 → 18.6 cleared p90. Returning Loveland 7.3 → 5.2; no sole-sub players. Biggest misses: Perine 10.1 → 31.6 (Chase Brown inactive), Douglas 6.0 → 26.0, Pickens 11.3 → 31.3, Bryant 10.9 → 27.1, Estime 7.9 → 23.7, Purdy 17.6 → 2.6, G. Wilson 11.1 → 25.6, Croskey-Merritt 6.8 → 21.2, Henry 13.2 → 0.4, J. Williams 18.4 → 5.9, Rodriguez 12.5 → 0.3. SNF (JAX 30–24): Pickens cleared p90; Tuten 19.3 → 11.5, J. Williams and Rodriguez under p10, Washington 11.0 → 1.4, Lawrence 19.1 → 13.6, Prescott 17.4 → 19.9, Lamb 14.0 → 11.2 (concussion, 4th quarter), Meyers 10.3 → 15.6. MNF (DET 17–10, dome): all nine in range; Likely 12.2 → 22.6 (7-96-1 on 11 targets, the whole NYG offense) the only one to beat the median by more than 5; Gibbs 25.2 → 24.4 (25-94-1, 4 catches), St. Brown 15.1 → 15.4 (played through the ribs, 5-104), J. Williams 11.1 → 16.0, Goff 17.9 → 13.0 (275 yds, 1 TD), McCarthy 14.8 → 11.8, LaPorta 10.4 → 5.5, Nabers 13.6 → 6.6 (3-34 on 8 targets), Skattebo 10.0 → 4.3 (7 touches; Tracy 10 carries) |
| 16 | 16 game winners (final) | 14/16 | Vegas 14/16 | Same picks as the market all week; missed MIN (WAS 17–10, Daniels over Cousins in the dome) and SF (KC 20–9 without Evans, Samuel, Guerendo). Holiday slate 4/4 (HOU in the rain, CHI in 20 mph wind, BUF, SEA), Saturday 2/2, Sunday 7/9; JAX 30–24 on SNF (pick correct, −3 covered); DET 17–10 on MNF (pick correct, −6 covered, total 50.5 well under). Best pick week of the season |

Open question after 4 weeks: the model regresses high-usage stars harder than
ESPN and has now lost to ESPN three weeks running on tracked players, and in
week 9 lost to the plain season average across the board. 2025 said the
regression was right; 2026 says otherwise. The "soft run D" ceiling flag went
1-for-7 on p90 hits in week 9.

## Known gaps

- Three-game usage window lags role changes by 2–3 weeks (Coleman, Cooper).
  A snap-share-trend feature and depth-chart input would help; not built yet.
- Projections are bottom-up per player; receivers aren't reconciled to their
  quarterback's passing projection. A reconciliation step is designed, not
  built.
- The QB median (quantile model) and mean (split model) use different inputs
  and can disagree (Allen week 9: 16.6 vs 19.9). The quantile side should
  move to the split inputs.
- Shadow corners aren't in any free data; manual input from weekly previews.
- Prior-season weight in the defense trait is too heavy for defenses that
  changed (Tampa Bay 2026 graded "above avg" despite historic raw numbers).
- Injury statuses are read from the Wednesday report; a Saturday re-run is
  needed every week. The model flags a teammate who is Out but not one who is
  *returning* (Breece Hall, week 9: Allen projected as lead back, got 8 carries).
- Vegas lines come from the schedules file and go stale; the week 9 PHI line
  moved from −3.5 to +3.5 after QB news. Re-pull lines on game day.
- Custom-scoring conversion (`src/yahoo_convert.py`) scales ceilings by the PPR
  ratio, which understates TD-driven ceilings in TD-heavy formats.
