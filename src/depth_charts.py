"""Weekly depth-chart ranks from nflverse (free). For each season, team, week and skill position: the player's rank on
the team's published depth chart as of the last snapshot before that week's first kickoff (walk-forward).

2023-2024 are weekly rows (depth_team = rank at a slot); 2025-2026 are timestamped snapshots (pos_rank = rank within
the position). Output: results/depth_charts_{season}.parquet with season, week, team, player_id, position, dc_rank.

Usage: python src/depth_charts.py 2026
"""
import sys
from pathlib import Path

import nflreadpy as nfl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POS = ["QB", "RB", "WR", "TE"]


def weekly_kickoffs(season):
    s = nfl.load_schedules([season]).to_pandas()
    s = s[s.game_type == "REG"]
    k = pd.to_datetime(s.gameday + " " + s.gametime.fillna("13:00"), errors="coerce").dt.tz_localize("US/Eastern").dt.tz_convert("UTC")
    return pd.DataFrame({"week": s.week, "kick": k}).groupby("week").kick.min()


def build(season):
    d = nfl.load_depth_charts([season]).to_pandas()
    if "dt" in d.columns:  # snapshot format (2025+)
        d["dt"] = pd.to_datetime(d.dt, utc=True)
        d = d[d.pos_abb.isin(POS) & d.gsis_id.notna()]
        kicks = weekly_kickoffs(season)
        out = []
        for w, kick in kicks.items():
            snaps = d[d.dt < kick]
            if snaps.empty:
                continue
            # per team, the latest snapshot before kickoff
            last = snaps.groupby("team").dt.max()
            s = snaps.merge(last.rename("last"), left_on="team", right_index=True)
            s = s[s.dt == s["last"]]
            out.append(pd.DataFrame({"season": season, "week": int(w), "team": s.team, "player_id": s.gsis_id,
                                     "position": s.pos_abb, "dc_rank": s.pos_rank.astype(int)}))
        t = pd.concat(out)
    else:  # weekly format (<= 2024)
        d = d[(d.game_type == "REG") & (d.formation == "Offense") & d.position.isin(POS) & d.gsis_id.notna()].copy()
        d["depth_team"] = pd.to_numeric(d.depth_team, errors="coerce")
        d = d.dropna(subset=["depth_team", "week"])
        t = pd.DataFrame({"season": season, "week": d.week.astype(int), "team": d.club_code, "player_id": d.gsis_id,
                          "position": d.position, "dc_rank": d.depth_team.astype(int)})
    t = t.sort_values("dc_rank").drop_duplicates(["season", "week", "team", "player_id"])
    t.to_parquet(ROOT / "results" / f"depth_charts_{season}.parquet", index=False)
    print(f"depth_charts_{season}: {len(t)} rows, weeks {t.week.min()}-{t.week.max()}, teams {t.team.nunique()}")
    return t


def add_depth_chart(df, season):
    """Merge dc_rank (1 = starter) and dc_starter onto a feature table; players not on the chart get rank 4."""
    f = ROOT / "results" / f"depth_charts_{season}.parquet"
    if not f.exists():
        df = df.copy(); df["dc_rank"] = 4; df["dc_starter"] = 0
        return df
    t = pd.read_parquet(f)[["week", "player_id", "dc_rank"]]
    out = df.merge(t, on=["week", "player_id"], how="left")
    out["dc_rank"] = out.dc_rank.fillna(4).clip(upper=4).astype(int)
    out["dc_starter"] = (out.dc_rank == 1).astype(int)
    return out


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 2026)
