"""Experiment: training-pool variants for RB/WR/TE/QB mean and median.
Reuses project.py's enrichment functions and feature groups by exec'ing its top half.
Tests: (A) 2025 walk-forward wk7-18, train 2025-prior-weeks [+2024]
       (B) 2026 live wk9-14, train 2025 [+2024] [+2026 prior weeks]
Scored on top-N + emerging like the ladder.
"""
import sys, re, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, QuantileRegressor
from sklearn.preprocessing import StandardScaler
import nflreadpy as nfl

ROOT = Path('/home/claude/improper_fantasy_football_predictor')
src = (ROOT/'src'/'project.py').read_text()
head = src.split('report = []')[0]
sys.argv = ['project.py', '2025', '2026', '15']
ns = {'__file__': str(ROOT/'src'/'project.py')}
exec(compile(head, 'project_head', 'exec'), ns)
GROUPS, TOPN, MIN_USAGE, DEF_C, PEDIGREE = ns['GROUPS'], ns['TOPN'], ns['MIN_USAGE'], ns['DEF_C'], ns['PEDIGREE']
QB_EFF = ns['QB_EFF']
tr25 = ns['tr_all']; tr24 = ns['QB_TRAIN_EXTRA']
enrich = [ns[f] for f in ('add_expl','add_qb','add_qb_components','add_def_tiers','add_pedigree','add_def_effect','add_cpoe','add_efficiency')]

# 2026 weekly feature tables, enriched, with fp filled from player stats
st = pd.read_parquet(ROOT/'data'/'player_stats_2026.parquet')
st = st[st.season_type == 'REG'][['player_id','week','fantasy_points_ppr','rushing_yards','rushing_tds','rushing_fumbles_lost','receiving_yards','receiving_tds','receptions','receiving_fumbles_lost']]
live = []
for w in range(7, 15):
    f = ROOT/'results'/f'features_2026_wk{w}.parquet'
    if not f.exists():
        continue
    d = pd.read_parquet(f)
    for fn in enrich:
        d = fn(d, 2026)
    d = d.drop(columns=['fp','played','rush_fp','rec_fp'], errors='ignore').merge(st, on=['player_id','week'], how='left')
    d['played'] = d.fantasy_points_ppr.notna().astype(int)
    d['fp'] = d.fantasy_points_ppr
    d['rush_fp'] = d.rushing_yards.fillna(0)*0.1 + d.rushing_tds.fillna(0)*6 - d.rushing_fumbles_lost.fillna(0)*2
    d['rec_fp'] = d.receiving_yards.fillna(0)*0.1 + d.receiving_tds.fillna(0)*6 + d.receptions.fillna(0) - d.receiving_fumbles_lost.fillna(0)*2
    d['pass_fp'] = d.fp - d.rush_fp - d.rec_fp
    d['season'] = 2026
    live.append(d)
live = pd.concat(live, ignore_index=True)
print('live rows', len(live), 'played', live.played.sum())

def prep(df, pos):
    col, mn = MIN_USAGE[pos]
    return df[(df.position == pos) & (df[col] >= mn) & (df.status != 'Out') & (df.weeks_since_last <= 3)].copy()

def fill(a, b, cols):
    med = a[cols].median()
    return a[cols].fillna(med), b[cols].fillna(med)

def fit_predict(a, b, cols, pos, alpha=20, median=False):
    Xa, Xb = fill(a, b, cols)
    sc = StandardScaler().fit(Xa)
    Xa, Xb = sc.transform(Xa), sc.transform(Xb)
    m = Ridge(alpha=alpha).fit(Xa, a.fp)
    out = {'mean': m.predict(Xb) + DEF_C[pos]*b.def_qb_delta.values}
    if median:
        q = QuantileRegressor(quantile=0.5, alpha=0.01, solver='highs').fit(Xa, a.fp)
        out['p50'] = q.predict(Xb) + DEF_C[pos]*b.def_qb_delta.values
    return out

def score(P, pos, cols=('mean',)):
    topn = TOPN[pos]
    top = P.groupby('week').fp_season.rank(ascending=False) <= topn
    emerging = ~top & ((P.fp_l3 - P.fp_season) >= 4) & (P.groupby('week').fp_l3.rank(ascending=False) <= topn)
    P = P[top | emerging]
    r = {'n': len(P)}
    for c in cols:
        r[c+'_MAE'] = round((P[c]-P.fp).abs().mean(), 3)
        r[c+'_rank'] = round(P.groupby('week').apply(lambda g: spearmanr(g[c], g.fp).correlation, include_groups=False).mean(), 3)
    r['season_MAE'] = round((P.fp_season-P.fp).abs().mean(), 3)
    return r

SETS = {'usage': lambda g: g['usage'], 'usage+env': lambda g: g['usage']+g['environment']}
res = []
for pos, grp in GROUPS.items():
    p25, p24, plive = prep(tr25, pos), prep(tr24, pos), prep(live, pos)
    p25, p24, plive = p25[p25.played==1], p24[p24.played==1], plive[plive.played==1]
    for sname, sf in SETS.items():
        cols = sf(grp)
        # A: 2025 walk-forward
        for pool in ['2025', '2024+2025']:
            out = []
            for w in range(7, 19):
                a = p25[p25.week < w]
                if pool == '2024+2025':
                    a = pd.concat([p24, a])
                b = p25[p25.week == w].copy()
                if b.empty: continue
                pr = fit_predict(a, b, cols, pos, median=True)
                b['mean'], b['p50'] = pr['mean'], pr['p50']
                out.append(b)
            P = pd.concat(out)
            res.append({'test': '2025wf', 'pos': pos, 'set': sname, 'pool': pool, **score(P, pos, ('mean','p50'))})
        # B: 2026 live walk-forward wk 9-14
        for pool in ['2025', '2024+2025', '2025+2026', '2024+2025+2026']:
            out = []
            for w in range(9, 15):
                a = p25.copy()
                if '2024' in pool: a = pd.concat([p24, a])
                if '2026' in pool: a = pd.concat([a, plive[plive.week < w]])
                b = plive[plive.week == w].copy()
                if b.empty: continue
                pr = fit_predict(a, b, cols, pos, median=True)
                b['mean'], b['p50'] = pr['mean'], pr['p50']
                out.append(b)
            P = pd.concat(out)
            res.append({'test': '2026live', 'pos': pos, 'set': sname, 'pool': pool, **score(P, pos, ('mean','p50'))})
    print(pos, 'done', flush=True)
R = pd.DataFrame(res)
pd.set_option('display.width', 200)
print(R.to_string())
R.to_csv(str(ROOT/'results'/'training_pool_experiment.csv'), index=False)
