"""Experiment 2: does the ridge/quantile shrinkage under-project elite-usage players in every season, and does a lower
alpha (or a nonlinear model) fix it? Three tests: 2025 wf (train 2024 + 2025 prior weeks), 2024 wf (train 2025 + 2024
prior weeks), 2026 live wk 9-14 (train 2024+2025). Scored on top-N + emerging; bias by utilization label."""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, QuantileRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path('/home/claude/improper_fantasy_football_predictor')
src = (ROOT/'src'/'project.py').read_text(); head = src.split('report = []')[0]
sys.argv = ['project.py', '2025', '2026', '15']
ns = {'__file__': str(ROOT/'src'/'project.py')}
exec(compile(head, 'project_head', 'exec'), ns)
GROUPS, TOPN, MIN_USAGE, DEF_C = ns['GROUPS'], ns['TOPN'], ns['MIN_USAGE'], ns['DEF_C']
tr25, tr24 = ns['tr_all'], ns['QB_TRAIN_EXTRA']
enrich = [ns[f] for f in ('add_expl','add_qb','add_qb_components','add_def_tiers','add_pedigree','add_def_effect','add_cpoe','add_efficiency')]
st = pd.read_parquet(ROOT/'data'/'player_stats_2026.parquet'); st = st[st.season_type=='REG'][['player_id','week','fantasy_points_ppr']]
live = []
for w in range(7, 15):
    f = ROOT/'results'/f'features_2026_wk{w}.parquet'
    if not f.exists(): continue
    d = pd.read_parquet(f)
    for fn in enrich: d = fn(d, 2026)
    d = d.drop(columns=['fp','played'], errors='ignore').merge(st, on=['player_id','week'], how='left')
    d['played'] = d.fantasy_points_ppr.notna().astype(int); d['fp'] = d.fantasy_points_ppr; d['season'] = 2026
    live.append(d)
live = pd.concat(live, ignore_index=True)
sys.path.insert(0, str(ROOT/'src'))
from role_volume import add_role_volume
tr25, tr24, live = add_role_volume(tr25), add_role_volume(tr24), add_role_volume(live)

def util(r):
    if r.position == 'RB': s = 0.4*r.snap_l3 + 0.4*r.carry_share_l3 + 0.2*min(r.target_share_l3/0.15, 1)
    elif r.position in ('WR','TE'): s = 0.35*r.snap_l3 + 0.65*min(r.target_share_l3/0.28, 1)
    else: return 'QB'
    return 'elite' if s >= 0.8 else 'high' if s >= 0.65 else 'mid' if s >= 0.5 else 'low'

def prep(df, pos):
    col, mn = MIN_USAGE[pos]
    d = df[(df.position==pos) & (df[col]>=mn) & (df.status!='Out') & (df.weeks_since_last<=3) & (df.played==1)].copy()
    d['util'] = d.apply(util, axis=1)
    return d

def fill(a, b, cols):
    med = a[cols].median(); return a[cols].fillna(med), b[cols].fillna(med)

def models(a, b, cols, pos, alpha):
    Xa, Xb = fill(a, b, cols); sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
    adj = DEF_C[pos]*b.def_qb_delta.values
    out = {'mean': Ridge(alpha=alpha).fit(Xa, a.fp).predict(Xb) + adj,
           'p50': QuantileRegressor(quantile=0.5, alpha=0.01, solver='highs').fit(Xa, a.fp).predict(Xb) + adj}
    return out

def gbm(a, b, cols, pos):
    Xa, Xb = fill(a, b, cols)
    m = HistGradientBoostingRegressor(loss='absolute_error', max_iter=300, learning_rate=0.04, max_depth=3, min_samples_leaf=40, l2_regularization=1.0, random_state=0).fit(Xa, a.fp)
    return m.predict(Xb) + DEF_C[pos]*b.def_qb_delta.values

def topmask(P, pos):
    topn = TOPN[pos]
    top = P.groupby('week').fp_season.rank(ascending=False) <= topn
    emerging = ~top & ((P.fp_l3-P.fp_season)>=4) & (P.groupby('week').fp_l3.rank(ascending=False)<=topn)
    return top | emerging



RV = {}
def prep_ret(df, pos):
    col, mn = MIN_USAGE[pos]
    d = df[(df.position==pos) & (df[col]>=mn) & (df.status!='Out') & (df.weeks_since_last>3) & (df.weeks_since_last<=10) & (df.played==1)].copy()
    d['missed'] = d.weeks_since_last-1
    return d

rows=[]
for pos in ['RB','WR','TE','QB']:
    grp = GROUPS[pos]; cols = (grp['usage'] if pos in ('RB','TE') else grp['usage']+grp['environment'])
    p25, p24 = prep(tr25,pos), prep(tr24,pos)
    parts=[]
    for tname, b in [('2025', prep_ret(tr25,pos)), ('2024', prep_ret(tr24,pos)), ('2026live', prep_ret(live,pos))]:
        if b.empty: continue
        b=b.copy(); m = models(pd.concat([p24,p25]), b, cols, pos, 20); b['raw_p50']=m['p50']; b['raw_mean']=m['mean']; b['test']=tname; parts.append(b)
    B=pd.concat(parts); B=B[B.fp_season>=8]; B['long']=B.missed>=5
    for lg, g in B.groupby('long'):
        for f in [1.0,0.9,0.8,0.65]:
            rows.append({'pos':pos,'long_absence':lg,'n':len(g),'factor':f,'MAE_p50':round((g.raw_p50*f-g.fp).abs().mean(),2),'bias_p50':round((g.raw_p50*f-g.fp).mean(),2),'MAE_mean':round((g.raw_mean*f-g.fp).abs().mean(),2)})
R=pd.DataFrame(rows); pd.set_option('display.width',200)
print(R.pivot_table(index=['pos','long_absence','n'],columns='factor',values=['MAE_p50','bias_p50','MAE_mean']).round(2).to_string())
