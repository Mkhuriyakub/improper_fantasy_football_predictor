"""Pull ESPN's weekly PPR projections (the public fantasy API behind fantasy.espn.com/football/players/projections)
and grade them against our logged boards. Benchmark only: nothing here feeds the model.

Usage:
  python src/espn_bench.py pull 2026            # -> data/espn_proj_2026.csv (week, espn_id, name, pos, team, espn, espn_actual)
  python src/espn_bench.py grade 2026 [weeks]   # our p50/mean vs ESPN on results/board_{season}_wk{W}.csv rows with actuals
  python src/espn_bench.py fill 2026 15         # write the espn column into results/board_2026_wk15.csv

The API returns, per player, the projection (statSourceId 1) and actual (statSourceId 0) for every scoring period of
the current and previous season; past weeks keep the final pre-game projection. leaguedefaults/3 is the PPR default.
The endpoint needs the host lm-api-reads.fantasy.espn.com to be allowed for this workspace.
"""
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE"}
URL = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}/segments/0/leaguedefaults/3?view=kona_player_info"


def pull(season, pages=3, limit=500):
    rows = []
    for page in range(pages):
        filt = {"players": {"filterSlotIds": {"value": [0, 2, 4, 6]}, "sortPercOwned": {"sortPriority": 1, "sortAsc": False},
                            "limit": limit, "offset": page * limit}}
        out = subprocess.run(["curl", "-sS", "-m", "120", URL.format(season=season), "-H", "Accept: application/json",
                              "-H", "X-Fantasy-Filter: " + json.dumps(filt)], capture_output=True, text=True, check=True).stdout
        players = json.loads(out).get("players", [])
        for e in players:
            p = e["player"]
            pos = POS.get(p.get("defaultPositionId"))
            if not pos:
                continue
            by_week = {}
            for s in p.get("stats", []):
                if s.get("statSplitTypeId") != 1 or s.get("seasonId") != season:
                    continue
                w = s["scoringPeriodId"]
                by_week.setdefault(w, {})["espn" if s["statSourceId"] == 1 else "espn_actual"] = s.get("appliedTotal")
            for w, v in by_week.items():
                rows.append(dict(season=season, week=w, espn_id=p["id"], name=p["fullName"], pos=pos, team=p.get("proTeamId"),
                                 espn=v.get("espn"), espn_actual=v.get("espn_actual"), status=p.get("injuryStatus")))
        if len(players) < limit:
            break
    d = pd.DataFrame(rows).drop_duplicates(["season", "week", "espn_id"])
    f = ROOT / "data" / f"espn_proj_{season}.csv"
    d.sort_values(["week", "espn"], ascending=[True, False]).to_csv(f, index=False)
    print(f"{f}: {d.espn_id.nunique()} players, weeks {d.week.min()}-{d.week.max()}, {d.espn.notna().sum()} projections")
    return d


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'\-]", "", s)
    return re.sub(r"\s+(jr|sr|ii|iii|iv|v)$", "", s).strip()


def attach(board, season, week):
    e = pd.read_csv(ROOT / "data" / f"espn_proj_{season}.csv")
    e = e[e.week == week].copy()
    e["k"] = e.name.map(norm)
    b = board.copy()
    b["k"] = b.player.map(norm)
    m = b.merge(e[["k", "pos", "espn", "espn_actual"]].rename(columns={"pos": "position"}), on=["k", "position"], how="left")
    return m.drop(columns="k")


def grade(season, weeks):
    rows = []
    for w in weeks:
        f = ROOT / "results" / f"board_{season}_wk{w}.csv"
        if not f.exists():
            continue
        b = pd.read_csv(f)
        if "actual" not in b or b.actual.notna().sum() == 0:
            continue
        if "fp_season" not in b:
            b["fp_season"] = float("nan")
        m = attach(b.drop(columns=[c for c in ("espn", "espn_actual") if c in b]), season, w)
        m = m[m.actual.notna() & m.espn.notna() & (m.espn > 0)]
        for pos, g in list(m.groupby("position")) + [("ALL", m)]:
            rows.append(dict(week=w, pos=pos, n=len(g),
                             ours_p50=(g.p50 - g.actual).abs().mean(), ours_mean=(g["mean"] - g.actual).abs().mean(),
                             espn=(g.espn - g.actual).abs().mean(), season_avg=(g.fp_season - g.actual).abs().mean(),
                             bias_p50=(g.p50 - g.actual).mean(), bias_mean=(g["mean"] - g.actual).mean(), bias_espn=(g.espn - g.actual).mean(),
                             closer_p50=((g.p50 - g.actual).abs() < (g.espn - g.actual).abs()).mean()))
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(r.round(2).to_string(index=False))
    pooled = r[r.pos == "ALL"]
    tot = pooled.n.sum()
    print("\npooled (n=%d): ours p50 %.2f | ours mean %.2f | ESPN %.2f | season avg %.2f | p50 closer on %.0f%% of players" % (
        tot, (pooled.ours_p50 * pooled.n).sum() / tot, (pooled.ours_mean * pooled.n).sum() / tot, (pooled.espn * pooled.n).sum() / tot,
        (pooled.season_avg * pooled.n).sum() / tot, 100 * (pooled.closer_p50 * pooled.n).sum() / tot))
    return r


if __name__ == "__main__":
    cmd, season = sys.argv[1], int(sys.argv[2])
    if cmd == "pull":
        pull(season)
    elif cmd == "grade":
        weeks = [int(x) for x in sys.argv[3:]] or range(1, 19)
        grade(season, weeks)
    elif cmd == "fill":
        w = int(sys.argv[3])
        f = ROOT / "results" / f"board_{season}_wk{w}.csv"
        b = pd.read_csv(f)
        m = attach(b.drop(columns=[c for c in ("espn", "espn_actual") if c in b]), season, w)
        b["espn"] = m.espn.values
        b.to_csv(f, index=False)
        print(f"{f}: espn filled for {b.espn.notna().sum()} of {len(b)} players")
