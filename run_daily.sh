#!/usr/bin/env bash
# Daily refresh: data, traits, features, projections, board, for the target week.
# Usage: ./run_daily.sh 2026 11
set -e
S=${1:-2026}; W=${2}
cd "$(dirname "$0")"
pip install -q --break-system-packages nflreadpy pandas pyarrow scikit-learn statsmodels scipy >/dev/null 2>&1 || true
python src/load_data.py 2025; python src/load_data.py 2024; python src/load_data.py $S
python - <<'PY'
import nflreadpy as nfl, os
for y in range(2015, 2024):
    p=f'data/player_stats_{y}.parquet'
    if not os.path.exists(p): nfl.load_player_stats(y).to_pandas().to_parquet(p,index=False)
if not os.path.exists('data/draft_picks.parquet'): nfl.load_draft_picks().to_pandas().to_parquet('data/draft_picks.parquet',index=False)
PY
for y in 2025 $S; do python src/expl_traits.py $y; python src/qb_traits.py $y; python src/def_tiers.py $y; python src/def_effect.py $y; python src/pedigree.py $y; python src/qb_efficiency.py $y; done
[ -f results/qb_efficiency_2024.parquet ] || python src/qb_efficiency.py 2024   # second QB training season (needs pbp 2023-24)
# third training season (2023; QB and TE): built once, kept in results/
if [ ! -f results/features_2023.parquet ]; then
  python src/load_data.py 2022; python src/load_data.py 2023
  for s in expl_traits qb_traits def_tiers def_effect pedigree qb_efficiency; do python src/$s.py 2023; done
  python src/features.py 2023
fi
[ -f results/features_2025.parquet ] || python src/features.py 2025
for y in 2023 2024 2025; do [ -f results/depth_charts_$y.parquet ] || python src/depth_charts.py $y; done
python src/depth_charts.py $S   # published depth charts, latest snapshot before each kickoff
python src/features.py $S $W
python src/project.py 2025 $S $W
python src/board.py $S $W
# ESPN's projections as a benchmark column on the board (needs lm-api-reads.fantasy.espn.com allowed; skipped otherwise)
(python src/espn_bench.py pull $S >/dev/null 2>&1 && python src/espn_bench.py fill $S $W) || echo "ESPN benchmark skipped (host not reachable)"
python src/export_ui.py $S $W
./run_checks.sh
