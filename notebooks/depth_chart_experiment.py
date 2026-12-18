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
sys.path.insert(0, str(ROOT/'src')); from depth_charts import add_depth_chart
tr25, tr24, tr23, live = add_depth_chart(tr25, 2025), add_depth_chart(tr24, 2024), add_depth_chart(tr23, 2023), add_depth_chart(live, 2026)
for t in (tr25, tr24, tr23, live):
    t['dc_x_vac'] = np.where(t.dc_rank <= 2, 1.0, 0.0) * (t.vac_touch_1 + t.vac_touch_2) if 'vac_touch_1' in t else 0.0
    t['dc_rank_inv'] = 1.0 / t.dc_rank
print('dc coverage live', live.dc_rank.lt(4).mean().round(2))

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



def fitp(a, b, cols, pos):
    Xa, Xb = fill(a, b, cols); sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
    adj = DEF_C[pos]*b.def_qb_delta.values
    return QuantileRegressor(quantile=0.5, alpha=0.01, solver='highs').fit(Xa, a.fp).predict(Xb)+adj, Ridge(alpha=20).fit(Xa, a.fp).predict(Xb)+adj
res=[]
tests = {'2025wf': (tr25, {'RB':[tr24],'WR':[],'TE':[tr24,tr23]}, range(7,19)),
         '2024wf': (tr24, {'RB':[tr25],'WR':[],'TE':[tr25,tr23]}, range(7,19)),
         '2026live': (live, {'RB':[tr24,tr25],'WR':[tr25],'TE':[tr23,tr24,tr25]}, range(9,15))}
for pos in ['RB','WR','TE']:
    base = GROUPS[pos]['usage'] if pos=='RB' else GROUPS[pos]['usage']+GROUPS[pos]['environment']
    variants = {'base': base, '+dc_rank': base+['dc_rank'], '+dc_starter': base+['dc_starter'], '+dc_rank_inv': base+['dc_rank_inv'], '+both': base+['dc_rank','dc_starter']}
    if pos=='RB': variants['+dc_x_vac'] = base+['dc_x_vac']; variants['+rank+dc_x_vac'] = base+['dc_rank','dc_x_vac']
    for tname,(tab,extras,weeks) in tests.items():
        for vname, cols in variants.items():
            out=[]
            for w in weeks:
                b = prep(tab[tab.week==w], pos).copy()
                if b.empty: continue
                own = prep(tab[tab.week<w], pos) if tname!='2026live' else None
                a = pd.concat([prep(e,pos) for e in extras[pos]] + ([own] if own is not None else []))
                if pos=='WR' and tname!='2026live': a = own
                b['p50'], b['mean'] = fitp(a, b, cols, pos); out.append(b)
            P=pd.concat(out); P=P[topmask(P,pos)]
            res.append({'pos':pos,'test':tname,'variant':vname,'p50_MAE':round((P.p50-P.fp).abs().mean(),3),'mean_MAE':round((P['mean']-P.fp).abs().mean(),3),'rank':round(P.groupby('week').apply(lambda g: spearmanr(g.p50,g.fp).correlation, include_groups=False).mean(),3)})
    print(pos, flush=True)
R=pd.DataFrame(res); pd.set_option('display.width',220)
print(R.pivot_table(index=['pos','variant'],columns='test',values=['p50_MAE','mean_MAE','rank']).round(3).to_string())
R.to_csv(ROOT/'results'/'depth_chart_experiment.csv', index=False)
