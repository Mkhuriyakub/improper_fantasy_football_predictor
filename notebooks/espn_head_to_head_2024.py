"""2025 walk-forward (weeks 7-18) of the final week-15 model, graded head-to-head against ESPN's stored 2025 weekly
projections. Training rows: 2024 full season (RB/TE/QB) + 2025 weeks before the target week; WR 2025 prior weeks only.
Population: ladder (top-N by season avg + emerging) and board-like (top 20/30/30/20 by our median each week)."""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, QuantileRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path('/home/claude/improper_fantasy_football_predictor')
src = (ROOT/'src'/'project.py').read_text(); head = src.split('report = []')[0]
sys.argv = ['project.py', '2025', '2026', '15']
ns = {'__file__': str(ROOT/'src'/'project.py')}
exec(compile(head, 'project_head', 'exec'), ns)
GROUPS, TOPN, MIN_USAGE, DEF_C, TWO, Q50A, THREE = ns['GROUPS'], ns['TOPN'], ns['MIN_USAGE'], ns['DEF_C'], ns['TWO_SEASON_POS'], ns['Q50_ALPHA'], ns['THREE_SEASON_POS']
tr25, tr24, tr23 = ns['tr_all'], ns['QB_TRAIN_EXTRA'], ns['TRAIN_EXTRA2']
sys.path.insert(0, str(ROOT/'src'))
from espn_bench import norm

def prep(df, pos):
    col, mn = MIN_USAGE[pos]
    return df[(df.position==pos) & (df[col]>=mn) & (df.status!='Out') & (df.weeks_since_last<=3) & (df.played==1)].copy()

def fill(a, b, cols):
    med = a[cols].median(); return a[cols].fillna(med), b[cols].fillna(med)

BEST = {'RB': 'usage', 'WR': 'usage+env', 'QB': 'usage+env', 'TE': 'usage+env'}
QB_SPLIT = list(dict.fromkeys(ns['_QB_PASS_BASE'] + ns['COMMON_ENV'] + ns['_QB_PASS_TAIL'] + ns['QB_RUSH']))
def recon_map(tabs):
    t = pd.concat(tabs); t = t[(t.played==1) & t.rec_fp.notna()]
    rec = t[t.position.isin(['WR','TE','RB'])].groupby(['season','week','team']).rec_fp.sum()
    qb = t[(t.position=='QB') & t.pass_fp.notna()].sort_values('pass_fp').groupby(['season','week','team']).pass_fp.last()
    j = pd.concat([rec, qb], axis=1).dropna(); j = j[j.pass_fp>0]
    return np.polyfit(j.pass_fp, j.rec_fp, 1)
out = []
for pos, grp in GROUPS.items():
    cols = grp['usage'] if BEST[pos] == 'usage' else grp['usage'] + grp['environment']
    p25, p24, p23 = prep(tr25, pos), prep(tr24, pos), prep(tr23, pos)
    for w in range(7, 19):
        a = p24[p24.week < w]
        if pos in TWO: a = pd.concat([p25, a])
        if pos in THREE: a = pd.concat([p23, a])
        b = p24[p24.week == w].copy()
        if b.empty: continue
        Xa, Xb = fill(a, b, cols); sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
        adj = DEF_C[pos] * b.def_qb_delta.values
        b['mean'] = Ridge(alpha=20).fit(Xa, a.fp).predict(Xb) + adj
        if pos == 'QB':
            Xa2, Xb2 = fill(a, b, QB_SPLIT); sc2 = StandardScaler().fit(Xa2); Xa2, Xb2 = sc2.transform(Xa2), sc2.transform(Xb2)
            b['p50'] = QuantileRegressor(quantile=0.5, alpha=Q50A.get(pos, 0.01), solver='highs').fit(Xa2, a.fp).predict(Xb2) + adj
            Xp_a, Xp_b = fill(a, b, ns['_QB_PASS_BASE'] + ns['COMMON_ENV'] + ns['_QB_PASS_TAIL']); scp = StandardScaler().fit(Xp_a)
            b['mean_pass'] = Ridge(alpha=ns['QB_PASS_ALPHA']).fit(scp.transform(Xp_a), a.pass_fp).predict(scp.transform(Xp_b))
        else:
            b['p50'] = QuantileRegressor(quantile=0.5, alpha=Q50A.get(pos, 0.01), solver='highs').fit(Xa, a.fp).predict(Xb) + adj
        out.append(b)
    print(pos, 'done', flush=True)
P = pd.concat(out)
b_slope, a_int = recon_map([tr25, tr23])
P['rec_frac'] = np.where(P.position=='RB', (P.rec_fp_l3/P.fp_l3.replace(0,np.nan)).clip(0,1).fillna(0.3), np.where(P.position.isin(['WR','TE']), 1.0, 0.0))
P['recon_f'] = 1.0
for w, g in P.groupby('week'):
    R = (g.p50.clip(lower=0)*g.rec_frac).groupby(g.team).sum()
    qbs = g[(g.position=='QB') & g.get('mean_pass', pd.Series(np.nan, index=g.index)).notna()].sort_values('attempts_l3').groupby('team').mean_pass.last()
    ratio = ((a_int + b_slope*qbs)/R.replace(0,np.nan)).dropna(); ratio = ratio/ratio.mean()
    f = (1 + 0.25*(ratio-1)).clip(0.85, 1.15)
    idx = g.index[g.position=='WR']; P.loc[idx, 'recon_f'] = g.loc[idx, 'team'].map(f).fillna(1.0).values
P['p50'] = P.p50 * P.recon_f
e = pd.read_csv(ROOT/'data'/'espn_proj_2024.csv'); e['k'] = e.name.map(norm)
P['k'] = P.player.map(norm)
P = P.merge(e[['k','pos','week','espn']].rename(columns={'pos':'position'}), on=['k','position','week'], how='left')
P = P[P.espn.notna() & (P.espn > 0)]
top = P.groupby(['position','week']).fp_season.rank(ascending=False) <= P.position.map(TOPN)
emerging = ~top & ((P.fp_l3 - P.fp_season) >= 4) & (P.groupby(['position','week']).fp_l3.rank(ascending=False) <= P.position.map(TOPN))
P['ladder'] = top | emerging
BOARD_N = {'QB': 20, 'RB': 30, 'WR': 30, 'TE': 20}
P['board'] = P.groupby(['position','week']).p50.rank(ascending=False) <= P.position.map(BOARD_N)
P['espn_board'] = P.groupby(['position','week']).espn.rank(ascending=False) <= P.position.map(BOARD_N)
def tab(g):
    return pd.Series({'n': len(g), 'our_p50': (g.p50-g.fp).abs().mean(), 'our_mean': (g['mean']-g.fp).abs().mean(), 'espn': (g.espn-g.fp).abs().mean(),
                      'season': (g.fp_season-g.fp).abs().mean(), 'p50_closer': ((g.p50-g.fp).abs() < (g.espn-g.fp).abs()).mean(),
                      'rank_ours': g.groupby('week').apply(lambda x: spearmanr(x.p50, x.fp).correlation, include_groups=False).mean(),
                      'rank_espn': g.groupby('week').apply(lambda x: spearmanr(x.espn, x.fp).correlation, include_groups=False).mean()})
pd.set_option('display.width', 220)
for name, mask in [('ladder: top-N + emerging', P.ladder), ('board: our top 20/30/30/20 by median', P.board), ("ESPN's top 20/30/30/20", P.espn_board), ('all with an ESPN projection', P.espn > 0)]:
    print('\n==', name); g = P[mask]
    print(g.groupby('position').apply(tab, include_groups=False).round(3).to_string()); print(tab(g).round(3).to_string())
g = P[P.ladder]
wk = g.groupby('week').apply(lambda x: pd.Series({'n': len(x), 'our_p50': (x.p50-x.fp).abs().mean(), 'espn': (x.espn-x.fp).abs().mean()}), include_groups=False).round(3)
print('\nby week (ladder):'); print(wk.to_string()); print('weeks we are closer:', int((wk.our_p50 < wk.espn).sum()), 'of', len(wk))
rng = np.random.default_rng(0)
for name, gg in [('ladder', g), ('board', P[P.board])]:
    d = (gg.p50-gg.fp).abs().values - (gg.espn-gg.fp).abs().values
    bs = np.array([rng.choice(d, len(d)).mean() for _ in range(5000)])
    print('%s: mean diff ours-espn %.3f, 95%% CI [%.3f, %.3f], P(ours better)=%.3f' % (name, d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (bs < 0).mean()))
P[['week','player','position','team','fp_season','fp_l3','p50','mean','espn','fp','ladder','board']].to_csv(ROOT/'results'/'espn_vs_model_2024_wf.csv', index=False)
