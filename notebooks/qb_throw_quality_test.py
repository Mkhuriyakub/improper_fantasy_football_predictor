"""QB throw-quality test: do depth-of-target and downfield-accuracy measures (Next Gen Stats intended / completed air
yards and aggressiveness; play-by-play 10+ air-yard completion rate and CPOE, behind-the-line rate) improve the QB
passing model beyond EPA, CPOE and the efficiency set already in it? And does a median / trimmed rushing input beat
the season-mean rushing input that lets one long run carry a quarterback's rushing projection?

Scored the repo's usual way: 2025 walk-forward (weeks 7-18, 2024 always in training) and 2026 live (weeks 7-12),
top-16 by season average + emerging, MAE and within-week rank correlation. Model code is untouched; this script only
reads the built feature files.

Usage: python notebooks/qb_throw_quality_test.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
import qb_model_experiments as X  # noqa: E402  (add_all-like loaders, prep, ridge, quant, feature lists)

pd.set_option("display.width", 250)
PRIOR_ATT = 60  # attempts of league-average prior for the walk-forward rates
TQ_NGS = ["tq_iay", "tq_cay", "tq_aggr"]
TQ_PBP = ["tq_comp10", "tq_cpoe10", "tq_blos", "tq_deep"]
TQ_ALL = TQ_NGS + TQ_PBP
RUSH_ALT = ["rush_fp_med", "rush_fp_trim", "rush_yds_med3"]


def add_base(df, season):
    """Everything project.py merges, but reading results/qb_efficiency_{season}.parquet instead of rebuilding it."""
    d = pd.read_parquet(ROOT / "results" / f"expl_def_{season}.parquet").rename(columns={"defteam": "opp"})
    df = df.merge(d, on=["opp", "week"], how="left")
    q = pd.read_parquet(ROOT / "results" / f"qb_traits_{season}.parquet")
    df = df.merge(q[["team", "week", "qb_id", "qb_name", "qb_epa", "qb_expl", "qb_changed"]], on=["team", "week"], how="left")
    st = pd.read_parquet(ROOT / "data" / f"player_stats_{season}.parquet")
    st = st[st.season_type == "REG"].sort_values(["player_id", "week"]).copy()
    st["pass_fp_g"] = st.passing_yards.fillna(0) * 0.04 + st.passing_tds.fillna(0) * 4 - st.passing_interceptions.fillna(0) * 2 - st.sack_fumbles_lost.fillna(0) * 2
    st["rush_fp_g"] = st.rushing_yards.fillna(0) * 0.1 + st.rushing_tds.fillna(0) * 6 - st.rushing_fumbles_lost.fillna(0) * 2
    g = st.groupby("player_id")
    st["pass_fp_l3"] = g.pass_fp_g.transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    st["pass_fp_season"] = g.pass_fp_g.transform(lambda s: s.shift().expanding().mean())
    st["rush_fp_season"] = g.rush_fp_g.transform(lambda s: s.shift().expanding().mean())
    # alternative rushing inputs, prior games only
    st["rush_fp_med"] = g.rush_fp_g.transform(lambda s: s.shift().expanding().median())
    st["rush_fp_trim"] = g.rush_fp_g.transform(lambda s: s.shift().expanding().apply(lambda v: (v.sum() - v.max()) / (len(v) - 1) if len(v) >= 3 else v.mean(), raw=False))
    st["rush_yds_med3"] = g.rushing_yards.transform(lambda s: s.shift().rolling(3, min_periods=1).median())
    keep = ["pass_fp_l3", "pass_fp_season", "rush_fp_season"] + RUSH_ALT
    latest = g[["pass_fp_g", "rush_fp_g", "rushing_yards"]].apply(lambda x: pd.Series({
        "pass_fp_l3_latest": x.pass_fp_g.tail(3).mean(), "pass_fp_season_latest": x.pass_fp_g.mean(), "rush_fp_season_latest": x.rush_fp_g.mean(),
        "rush_fp_med_latest": x.rush_fp_g.median(),
        "rush_fp_trim_latest": (x.rush_fp_g.sum() - x.rush_fp_g.max()) / (len(x) - 1) if len(x) >= 3 else x.rush_fp_g.mean(),
        "rush_yds_med3_latest": x.rushing_yards.tail(3).median()}))
    df = df.merge(st[["player_id", "week"] + keep], on=["player_id", "week"], how="left")
    df = df.merge(latest, left_on="player_id", right_index=True, how="left")
    for c in keep:
        df[c] = df[c].fillna(df[c + "_latest"])
    df["pass_fp"] = df.fp - df.rush_fp - df.rec_fp
    t = pd.read_parquet(ROOT / "results" / f"def_tiers_{season}.parquet").rename(columns={"defteam": "opp"})
    df = df.merge(t[["opp", "week", "def_rel_epa", "def_tier"]], on=["opp", "week"], how="left")
    df["def_rel_epa"] = df.def_rel_epa.fillna(0)
    d = pd.read_parquet(ROOT / "results" / f"def_effect_{season}.parquet").rename(columns={"defteam": "opp"})
    df = df.merge(d[["opp", "week", "def_qb_delta", "def_blitz", "def_pressure"]], on=["opp", "week"], how="left")
    df["def_qb_delta"] = df.def_qb_delta.fillna(0)
    e = pd.read_parquet(ROOT / "results" / f"qb_efficiency_{season}.parquet")
    df = df.merge(e[["player_id", "week"] + X.EFF], on=["player_id", "week"], how="left")
    return df.merge(ngs_quality(season), on=["player_id", "week"], how="left").merge(pbp_quality(season), on=["player_id", "week"], how="left")


def _grid_ffill(frame, cols):
    full = pd.MultiIndex.from_product([frame.player_id.unique(), range(1, 19)], names=["player_id", "week"]).to_frame(index=False)
    out = full.merge(frame, how="left").sort_values(["player_id", "week"])
    out[cols] = out.groupby("player_id")[cols].ffill()
    return out


def ngs_quality(season):
    """Walk-forward season-to-date NGS intended air yards / attempt, completed air yards / completion, aggressiveness;
    attempt-weighted, prior weeks only, shrunk toward the league mean with a PRIOR_ATT-attempt prior. Includes CPOE the
    same way (cpoe_std), so the production CPOE input is rebuilt here identically to project.py (40-attempt prior at 0)."""
    n = pd.read_parquet(ROOT / "data" / "ngs_passing.parquet")
    n = n[(n.season == season) & (n.week > 0)].sort_values("week").copy()
    n["comp"] = n.completions.fillna(0)
    lg = dict(iay=np.average(n.avg_intended_air_yards, weights=n.attempts), cay=np.average(n.avg_completed_air_yards.fillna(0), weights=n.comp),
              aggr=np.average(n.aggressiveness, weights=n.attempts))
    g = n.groupby("player_gsis_id")
    def prior(col, w):
        return (g[col].transform(lambda s: s.cumsum() - s) if w is None else
                (n[col] * n[w]).groupby(n.player_gsis_id).transform(lambda s: s.cumsum() - s))
    att = g.attempts.transform(lambda s: s.cumsum() - s)
    comp = g.comp.transform(lambda s: s.cumsum() - s)
    n["tq_iay"] = (prior("avg_intended_air_yards", "attempts") + lg["iay"] * PRIOR_ATT) / (att + PRIOR_ATT)
    n["tq_cay"] = (prior("avg_completed_air_yards", "comp") + lg["cay"] * PRIOR_ATT * 0.6) / (comp + PRIOR_ATT * 0.6)
    n["tq_aggr"] = (prior("aggressiveness", "attempts") + lg["aggr"] * PRIOR_ATT) / (att + PRIOR_ATT)
    cx = (n.completion_percentage_above_expectation * n.attempts).groupby(n.player_gsis_id).transform(lambda s: s.cumsum() - s)
    n["cpoe_std"] = cx / (att + 40)
    n = n[["player_gsis_id", "week"] + TQ_NGS + ["cpoe_std"]].rename(columns={"player_gsis_id": "player_id"})
    # each row holds the pre-game state for its own week; the grid ffill carries that through byes, and a row for the
    # week after the last game carries the post-last-game state (target weeks beyond the data)
    raw = pd.read_parquet(ROOT / "data" / "ngs_passing.parquet")
    raw = raw[(raw.season == season) & (raw.week > 0)]
    tail_rows = []
    for pid, h in raw.sort_values("week").groupby("player_gsis_id"):
        a = h.attempts.sum(); c = h.completions.fillna(0).sum()
        tail_rows.append(dict(player_id=pid, week=int(h.week.max()) + 1,
                              tq_iay=((h.avg_intended_air_yards * h.attempts).sum() + lg["iay"] * PRIOR_ATT) / (a + PRIOR_ATT),
                              tq_cay=((h.avg_completed_air_yards.fillna(0) * h.completions.fillna(0)).sum() + lg["cay"] * PRIOR_ATT * 0.6) / (c + PRIOR_ATT * 0.6),
                              tq_aggr=((h.aggressiveness * h.attempts).sum() + lg["aggr"] * PRIOR_ATT) / (a + PRIOR_ATT),
                              cpoe_std=(h.completion_percentage_above_expectation * h.attempts).sum() / (a + 40)))
    n = pd.concat([n, pd.DataFrame(tail_rows)]).drop_duplicates(["player_id", "week"], keep="last")
    n = n[n.week <= 18]
    return _grid_ffill(n, TQ_NGS + ["cpoe_std"])


def pbp_quality(season):
    """Walk-forward per QB: completion rate and CPOE on 10+ air-yard attempts, share of attempts at/behind the line,
    share of attempts 10+ air yards; prior games only; shrunk toward league rates with a PRIOR_ATT-attempt prior."""
    p = pd.read_parquet(ROOT / "data" / f"pbp_{season}.parquet")
    p = p[(p.season_type == "REG") & (p.pass_attempt == 1) & (p.play_type == "pass") & p.air_yards.notna() & p.passer_player_id.notna()].copy()
    p["deep"] = (p.air_yards >= 10).astype(int)
    p["blos"] = (p.air_yards <= 0).astype(int)
    p["comp10"] = ((p.air_yards >= 10) & (p.complete_pass == 1)).astype(int)
    p["cpoe10"] = np.where(p.air_yards >= 10, p.cpoe.fillna(0), 0.0)
    p["cpoe10_n"] = ((p.air_yards >= 10) & p.cpoe.notna()).astype(int)
    lg = dict(comp10=p.comp10.sum() / p.deep.sum(), cpoe10=p.cpoe10.sum() / p.cpoe10_n.sum(), blos=p.blos.mean(), deep=p.deep.mean())
    g = p.groupby(["passer_player_id", "week"]).agg(att=("deep", "size"), deep=("deep", "sum"), blos=("blos", "sum"), comp10=("comp10", "sum"),
                                                    cpoe10=("cpoe10", "sum"), cpoe10_n=("cpoe10_n", "sum")).reset_index().sort_values("week")
    rows = []
    for pid, h in g.groupby("passer_player_id"):
        cum = h[["att", "deep", "blos", "comp10", "cpoe10", "cpoe10_n"]].cumsum()
        for i, w in enumerate(list(h.week.values) + [int(h.week.values[-1]) + 1]):
            c = cum.iloc[i - 1] if i > 0 else pd.Series(0.0, index=cum.columns)
            rows.append(dict(player_id=pid, week=int(w),
                             tq_comp10=(c.comp10 + lg["comp10"] * PRIOR_ATT * 0.3) / (c.deep + PRIOR_ATT * 0.3),
                             tq_cpoe10=(c.cpoe10 + lg["cpoe10"] * PRIOR_ATT * 0.3) / (c.cpoe10_n + PRIOR_ATT * 0.3),
                             tq_blos=(c.blos + lg["blos"] * PRIOR_ATT) / (c.att + PRIOR_ATT),
                             tq_deep=(c.deep + lg["deep"] * PRIOR_ATT) / (c.att + PRIOR_ATT)))
    q = pd.DataFrame(rows).drop_duplicates(["player_id", "week"], keep="last")
    q = q[q.week <= 18]
    return _grid_ffill(q, TQ_PBP)


PASS = X.QB_PASS + X.EFF           # production passing set (alpha 20)
RUSH = X.QB_RUSH                   # production rushing set
RUSH_MED = [c for c in RUSH if c != "rush_fp_season"] + ["rush_fp_med"]
RUSH_TRIM = [c for c in RUSH if c != "rush_fp_season"] + ["rush_fp_trim"]
RUSH_MED3 = [c for c in RUSH if c not in ("rush_fp_season", "rush_yds_l3")] + ["rush_fp_med", "rush_yds_med3"]
MEDIAN = X.QB_USAGE + X.QB_ENV + X.EFF  # the board's p50 input set ("usage+env" for QB)


def split(a, b, pcols, rcols, alpha=20):
    return X.ridge(a, b, pcols, "pass_fp", alpha) + X.ridge(a, b, rcols, "rush_fp", 20)


VARIANTS = {
    "season avg": lambda a, b: b.fp_season.values,
    "mean: current (pass+eff a20 / rush)": lambda a, b: split(a, b, PASS, RUSH),
    "mean: +IAY": lambda a, b: split(a, b, PASS + ["tq_iay"], RUSH),
    "mean: +IAY+CAY+aggr": lambda a, b: split(a, b, PASS + TQ_NGS, RUSH),
    "mean: +comp10+cpoe10": lambda a, b: split(a, b, PASS + ["tq_comp10", "tq_cpoe10"], RUSH),
    "mean: +blos+deep": lambda a, b: split(a, b, PASS + ["tq_blos", "tq_deep"], RUSH),
    "mean: +all throw quality": lambda a, b: split(a, b, PASS + TQ_ALL, RUSH),
    "mean: rush median": lambda a, b: split(a, b, PASS, RUSH_MED),
    "mean: rush trimmed": lambda a, b: split(a, b, PASS, RUSH_TRIM),
    "mean: rush median + med3 yds": lambda a, b: split(a, b, PASS, RUSH_MED3),
    "mean: +all TQ + rush median": lambda a, b: split(a, b, PASS + TQ_ALL, RUSH_MED),
    "p50: current (usage+env+eff)": lambda a, b: X.quant(a, b, MEDIAN, "fp"),
    "p50: +IAY": lambda a, b: X.quant(a, b, MEDIAN + ["tq_iay"], "fp"),
    "p50: +all throw quality": lambda a, b: X.quant(a, b, MEDIAN + TQ_ALL, "fp"),
    "p50: +all TQ + rush median": lambda a, b: X.quant(a, b, [c for c in MEDIAN if c != "rush_yds_l3"] + TQ_ALL + ["rush_fp_med", "rush_yds_med3"], "fp"),
}


def passing_only(name):
    return name.startswith("mean:")


def score(P, label):
    top = P.groupby("week").fp_season.rank(ascending=False) <= 16
    emerging = ~top & ((P.fp_l3 - P.fp_season) >= 4) & (P.groupby("week").fp_l3.rank(ascending=False) <= 16)
    S = P[top | emerging].copy()
    S["iay_terc"] = pd.qcut(S.tq_iay.fillna(S.tq_iay.median()), 3, labels=["short", "mid", "deep"])
    out = []
    for name in VARIANTS:
        err = S[name] - S.fp
        bias = (-err).groupby(S.iay_terc, observed=True).mean()
        row = dict(variant=name, MAE=err.abs().mean(),
                   rank=S.groupby("week").apply(lambda g: spearmanr(g[name], g.fp).correlation, include_groups=False).mean(),
                   bias_short=bias["short"], bias_mid=bias["mid"], bias_deep=bias["deep"])
        if name + "_pass" in S:
            row["pass_MAE"] = (S[name + "_pass"] - S.pass_fp).abs().mean()
        if name + "_rush" in S:
            row["rush_MAE"] = (S[name + "_rush"] - S.rush_fp).abs().mean()
        out.append(row)
    r = pd.DataFrame(out).set_index("variant").round(3)
    print(f"\n== {label}: n={len(S)} QB-weeks (top-16 + emerging); bias = actual - projection by intended-air-yards tercile")
    print(r.to_string())
    return S


def apply_variants(a, b):
    b = b.copy()
    for name, f in VARIANTS.items():
        b[name] = f(a, b) + (0 if name == "season avg" else 10 * b.def_qb_delta.values)
    # component errors for the split variants
    for name, pcols, rcols in [("mean: current (pass+eff a20 / rush)", PASS, RUSH), ("mean: +all throw quality", PASS + TQ_ALL, RUSH),
                               ("mean: +IAY", PASS + ["tq_iay"], RUSH), ("mean: +comp10+cpoe10", PASS + ["tq_comp10", "tq_cpoe10"], RUSH),
                               ("mean: rush median", PASS, RUSH_MED), ("mean: rush trimmed", PASS, RUSH_TRIM), ("mean: rush median + med3 yds", PASS, RUSH_MED3)]:
        b[name + "_pass"] = X.ridge(a, b, pcols, "pass_fp", 20) + 10 * b.def_qb_delta.values
        b[name + "_rush"] = X.ridge(a, b, rcols, "rush_fp", 20)
    return b


def run_walkforward(train_df, extra_train=None):
    out = []
    for w in range(7, 19):
        a, b = train_df[train_df.week < w], train_df[train_df.week == w]
        if extra_train is not None:
            a = pd.concat([extra_train, a])
        if b.empty:
            continue
        out.append(apply_variants(a, b))
    return pd.concat(out)


if __name__ == "__main__":
    f24 = X.prep(add_base(pd.read_parquet(ROOT / "results" / "features_2024.parquet"), 2024))
    f25 = X.prep(add_base(pd.read_parquet(ROOT / "results" / "features_2025.parquet"), 2025))
    live = []
    for w in range(7, 13):
        f = ROOT / "results" / f"features_2026_wk{w}.parquet"
        if f.exists():
            live.append(X.prep(add_base(pd.read_parquet(f), 2026)))
    f26 = pd.concat(live)
    f26 = f26[f26.fp.notna()]
    print("training rows: 2024", len(f24), "2025", len(f25), "| live 2026 wks 7-12 with actuals:", len(f26))
    print("throw-quality coverage 2025:", f25[TQ_ALL].notna().mean().round(2).to_dict())
    print("correlation of the new inputs with what is already in the model (2025 QB rows):")
    print(f25[["eff_epa", "cpoe_std", "eff_anya"] + TQ_ALL].corr().loc[TQ_ALL, ["eff_epa", "cpoe_std", "eff_anya"]].round(2).to_string())

    S_wf = score(run_walkforward(f25, extra_train=f24), "2025 walk-forward weeks 7-18, train 2024 + 2025 weeks < w")
    S_wf24 = score(run_walkforward(f24), "2024 walk-forward weeks 7-18, train 2024 weeks < w (smaller sample)")
    S_live = score(apply_variants(pd.concat([f24, f25]), f26), "2026 live weeks 7-12, train 2024 + 2025")

    # pooled verdict
    pooled = pd.concat([S_wf.assign(set="2025wf"), S_live.assign(set="2026live")])
    print("\n== pooled 2025 walk-forward + 2026 live")
    rows = []
    for name in VARIANTS:
        err = pooled[name] - pooled.fp
        rows.append(dict(variant=name, MAE=err.abs().mean(), rank=pooled.groupby(["set", "week"]).apply(lambda g: spearmanr(g[name], g.fp).correlation, include_groups=False).mean()))
    print(pd.DataFrame(rows).set_index("variant").round(3).to_string())

    # Nix and a few comparison QBs on 2026 live weeks
    names = ["Bo Nix", "Patrick Mahomes", "Josh Allen", "Joe Burrow", "Drake Maye", "C.J. Stroud", "Deshaun Watson", "Cam Ward"]
    cols = ["player", "week", "opp", "fp", "pass_fp", "rush_fp", "tq_iay", "tq_comp10", "cpoe_std", "season avg",
            "mean: current (pass+eff a20 / rush)", "mean: +all throw quality", "mean: current (pass+eff a20 / rush)_rush", "mean: rush median_rush", "p50: current (usage+env+eff)", "p50: +all throw quality"]
    L = apply_variants(pd.concat([f24, f25]), f26)
    print("\n== 2026 live, selected QBs (train 2024+2025)")
    print(L[L.player.isin(names)].sort_values(["player", "week"])[cols].round(1).to_string(index=False))
    g = L[L.player.isin(names)].groupby("player")[["fp", "season avg", "mean: current (pass+eff a20 / rush)", "mean: +all throw quality", "mean: +all TQ + rush median", "p50: current (usage+env+eff)", "p50: +all throw quality"]].mean().round(1)
    g["n"] = L[L.player.isin(names)].groupby("player").size()
    print("\n== per-QB mean over 2026 live weeks")
    print(g.sort_values("fp", ascending=False).to_string())
    # coefficient view: what the passing ridge does with the new inputs on 2024+2025
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    a = pd.concat([f24, f25]); cols_c = PASS + TQ_ALL
    Xa = a[cols_c].fillna(a[cols_c].median())
    m = Ridge(alpha=20).fit(StandardScaler().fit_transform(Xa), a.pass_fp)
    print("\n== standardized passing coefficients, 2024+2025 fit (points per 1 SD):")
    print(pd.Series(m.coef_, index=cols_c).round(2).sort_values().to_string())
