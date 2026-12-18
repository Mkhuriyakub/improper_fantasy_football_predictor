"""QB-receiver reconciliation test. For each team-week: the team's projected receiving points (WR + TE medians, plus the
receiving share of RB medians) vs the amount its quarterback's passing projection supports (linear map fit on training
team-weeks: actual receiving PPR points of WR/TE/RB vs the QB's actual passing points). Receivers are scaled part of the
way toward that target. Scored on 2025 wf, 2024 wf, 2026 live wk 9-14 (top-N + emerging) for lambda in 0 / .25 / .5 / 1.
"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, QuantileRegressor, LinearRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path('/home/claude/improper_fantasy_football_predictor')
src = (ROOT/'src'/'project.py').read_text(); head = src.split('report = []')[0]
sys.argv = ['project.py', '2025', '2026', '15']
ns = {'__file__': str(ROOT/'src'/'project.py')}
exec(compile(head, 'project_head', 'exec'), ns)
GROUPS, TOPN, MIN_USAGE, DEF_C, Q50A = ns['GROUPS'], ns['TOPN'], ns['MIN_USAGE'], ns['DEF_C'], ns['Q50_ALPHA']
QB_PASS = ns['_QB_PASS_BASE'] + ns['COMMON_ENV'] + ns['_QB_PASS_TAIL']
tr25, tr24, tr23 = ns['tr_all'], ns['QB_TRAIN_EXTRA'], ns['TRAIN_EXTRA2']
enrich = [ns[f] for f in ('add_expl','add_qb','add_qb_components','add_def_tiers','add_pedigree','add_def_effect','add_cpoe','add_efficiency')]
add_rv, add_sxt = ns['add_role_volume'], ns['add_share_x_total']

st = pd.read_parquet(ROOT/'data'/'player_stats_2026.parquet')
st = st[st.season_type == 'REG'][['player_id','week','fantasy_points_ppr','rushing_yards','rushing_tds','rushing_fumbles_lost','receiving_yards','receiving_tds','receptions','receiving_fumbles_lost']]
live = []
for w in range(9, 15):
    d = pd.read_parquet(ROOT/'results'/f'features_2026_wk{w}.parquet')
    d = add_sxt(add_rv(d))
    for fn in enrich: d = fn(d, 2026)
    d = d.drop(columns=['fp','played','rush_fp','rec_fp','pass_fp'], errors='ignore').merge(st, on=['player_id','week'], how='left')
    d['played'] = d.fantasy_points_ppr.notna().astype(int); d['fp'] = d.fantasy_points_ppr
    d['rush_fp'] = d.rushing_yards.fillna(0)*0.1 + d.rushing_tds.fillna(0)*6 - d.rushing_fumbles_lost.fillna(0)*2
    d['rec_fp'] = d.receiving_yards.fillna(0)*0.1 + d.receiving_tds.fillna(0)*6 + d.receptions.fillna(0) - d.receiving_fumbles_lost.fillna(0)*2
    d['pass_fp'] = d.fp - d.rush_fp - d.rec_fp; d['season'] = 2026
    live.append(d)
live = pd.concat(live, ignore_index=True)

def prep(df, pos, played=True):
    col, mn = MIN_USAGE[pos]
    d = df[(df.position==pos) & (df[col]>=mn) & (df.status!='Out') & (df.weeks_since_last<=3)].copy()
    return d[d.played==1] if played else d
def fill(a, b, cols):
    med = a[cols].median(); return a[cols].fillna(med), b[cols].fillna(med)
def p50(a, b, cols, pos):
    Xa, Xb = fill(a, b, cols); sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
    return QuantileRegressor(quantile=0.5, alpha=Q50A.get(pos, 0.01), solver='highs').fit(Xa, a.fp).predict(Xb) + DEF_C[pos]*b.def_qb_delta.values
def qb_pass_pred(a, b):
    Xa, Xb = fill(a, b, QB_PASS); sc = StandardScaler().fit(Xa)
    return Ridge(alpha=ns['QB_PASS_ALPHA']).fit(sc.transform(Xa), a.pass_fp).predict(sc.transform(Xb))
def topmask(P, pos):
    topn = TOPN[pos]; top = P.groupby('week').fp_season.rank(ascending=False) <= topn
    em = ~top & ((P.fp_l3-P.fp_season)>=4) & (P.groupby('week').fp_l3.rank(ascending=False)<=topn); return top|em

def team_rec_map(train):
    """a, b: team receiving points (WR+TE+RB rec_fp, players who played) ~ a + b * QB passing points (team's top passer)."""
    t = train[train.played==1]
    rec = t[t.position.isin(['WR','TE','RB'])].groupby(['season','week','team']).rec_fp.sum()
    qb = t[t.position=='QB'].sort_values('pass_fp').groupby(['season','week','team']).pass_fp.last()
    j = pd.concat([rec, qb], axis=1).dropna(); j = j[(j.pass_fp > 0)]
    lr = LinearRegression().fit(j[['pass_fp']], j.rec_fp); return lr.intercept_, lr.coef_[0]

POOL = {'RB': lambda p25,p24,p23: (p24, p25), 'WR': lambda p25,p24,p23: (None, p25), 'TE': lambda p25,p24,p23: (p23, p24, p25), 'QB': lambda p25,p24,p23: (p23, p24, p25)}
res = []
tests = {'2025wf': (tr25, [tr24, tr23], range(7,19)), '2024wf': (tr24, [tr25, tr23], range(7,19)), '2026live': (live, [tr25, tr24, tr23], range(9,15))}
for tname, (test_tab, extras, weeks) in tests.items():
    folds = []
    for w in weeks:
        b_all = test_tab[test_tab.week == w]
        if b_all.empty: continue
        preds = {}
        for pos in ['RB','WR','TE']:
            cols = GROUPS[pos]['usage'] if pos == 'RB' else GROUPS[pos]['usage']+GROUPS[pos]['environment']
            own = prep(test_tab[test_tab.week < w], pos)
            ex = []
            if pos == 'RB': ex = [prep(extras[0], pos)]
            if pos == 'TE': ex = [prep(e, pos) for e in extras[:2]]
            if tname == '2026live': ex = [prep(e, pos) for e in extras[:(1 if pos=='RB' else 2 if pos=='TE' else 1)]]
            a = pd.concat(ex + [own]) if pos != 'WR' or tname == '2026live' else own
            if pos == 'WR' and tname == '2026live': a = prep(extras[0], pos)
            b = prep(b_all, pos).copy(); b['p50'] = p50(a, b, cols, pos); b['pos'] = pos; preds[pos] = b
        # QB passing projection for each team
        aq = pd.concat([prep(e, 'QB') for e in extras[:2]] + [prep(test_tab[test_tab.week < w], 'QB')])
        bq = prep(b_all, 'QB', played=False).copy(); bq['pass_pred'] = qb_pass_pred(aq, bq)
        starter = bq.sort_values('attempts_l3').groupby('team').last()[['pass_pred']]
        folds.append((w, preds, starter))
    # fit the receiving map once per test on the training seasons (not the test season)
    trn = pd.concat(extras[:2])
    a_int, b_slope = team_rec_map(trn)
    for lam in [0.0, 0.25, 0.5, 1.0]:
        allp = []
        for w, preds, starter in folds:
            P = pd.concat(preds.values()).copy()
            P['rec_frac'] = np.where(P.pos == 'RB', (P.rec_fp_l3 / P.fp_l3.replace(0, np.nan)).clip(0, 1).fillna(0.3), 1.0)
            P['rec_proj'] = P.p50.clip(lower=0) * P.rec_frac
            R = P.groupby('team').rec_proj.sum()
            T = a_int + b_slope * starter.pass_pred
            ratio = (T / R.replace(0, np.nan)).dropna()
            ratio = ratio / ratio.mean()  # centered: redistribute between teams, no level change
            f = (1 + lam * (ratio - 1)).clip(0.85, 1.15)
            P['f'] = P.team.map(f).fillna(1.0)
            P['adj'] = P.p50 - P.rec_proj + P.rec_proj * P.f
            allp.append(P)
        A = pd.concat(allp)
        for pos in ['RB','WR','TE']:
            g = A[A.pos == pos]; g = g[topmask(g, pos)]
            res.append({'test': tname, 'pos': pos, 'lambda': lam, 'n': len(g), 'MAE': round((g.adj-g.fp).abs().mean(), 3),
                        'rank': round(g.groupby('week').apply(lambda x: spearmanr(x.adj, x.fp).correlation, include_groups=False).mean(), 3),
                        'mean_f': round(g.f.mean(), 3), 'sd_f': round(g.f.std(), 3)})
    print(tname, 'done', 'map a=%.2f b=%.2f' % (a_int, b_slope), flush=True)
R = pd.DataFrame(res); pd.set_option('display.width', 220)
print(R.pivot_table(index=['pos','lambda'], columns='test', values=['MAE','rank']).round(3).to_string())
print(R[R['lambda']==1.0][['test','pos','mean_f','sd_f']].to_string())
R.to_csv(ROOT/'results'/'reconciliation_experiment_centered.csv', index=False)
