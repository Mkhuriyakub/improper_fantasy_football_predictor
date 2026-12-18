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



def derive(d):
    d = d.copy()
    d['touch_share_x_total'] = d.touch_share_l3.fillna(0) * d.implied_total
    d['rz_share_x_total'] = d.rz_share.fillna(0) * d.implied_total
    for c in ('touches_last','targets_last','snap_last','snap_trend','fp_std_l3'):
        if c not in d: d[c] = np.nan
    d['exp_touches'] = d.touch_share_l3.fillna(0) * d.off_plays_pg
    d['exp_carries'] = d.carry_share_l3.fillna(0) * d.off_plays_pg * d.off_neutral_run_rate
    d['exp_targets'] = d.target_share_l3.fillna(0) * d.off_dropbacks_pg
    d['share_x_total_rb'] = d.touch_share_l3.fillna(0) * d.implied_total
    d['share_x_total_wr'] = d.target_share_l3.fillna(0) * d.implied_total
    d['air_x_db'] = d.air_share_l3.fillna(0) * d.off_dropbacks_pg
    d['rz_x_total'] = d.rz_share.fillna(0) * d.implied_total
    return d
tr23 = ns['load_extra_train'](2023)
tr23 = ns['add_role_volume'](tr23) if 'vac_touch_1' not in tr23 else tr23
tr25d, tr24d, tr23d, lived = derive(tr25), derive(tr24), derive(tr23), derive(live)
print('2023 rows', len(tr23d))

def q50(a,b,cols,pos,alpha):
    return None

sys.path.insert(0, str(ROOT/'src')); from espn_bench import norm
E = {y: pd.read_csv(ROOT/'data'/f'espn_proj_{y}.csv') for y in (2024, 2025, 2026)}
for y in E: E[y]['k'] = E[y].name.map(norm)
def espn_join(P, season):
    P = P.copy(); P['k'] = P.player.map(norm)
    return P.merge(E[season][['k','pos','week','espn']].rename(columns={'pos':'position'}), on=['k','position','week'], how='left')
res=[]
for pos in ['RB','WR','TE','QB']:
    grp = GROUPS[pos]; cols = grp['usage'] if pos in ('RB','TE') else grp['usage']+grp['environment']
    p25, p24, p23, plv = prep(tr25d,pos), prep(tr24d,pos), prep(tr23d,pos), prep(lived,pos)
    two = pos != 'WR'
    for tname, season, folds in [
        ('2025wf', 2025, [(lambda w: (pd.concat([p24, p25[p25.week<w]]) if two else p25[p25.week<w]), lambda w: pd.concat([p23, p24, p25[p25.week<w]]) if two else pd.concat([p23, p25[p25.week<w]]), p25)]),
        ('2024wf', 2024, [(lambda w: (pd.concat([p25, p24[p24.week<w]]) if two else p24[p24.week<w]), lambda w: pd.concat([p23, p25, p24[p24.week<w]]) if two else pd.concat([p23, p24[p24.week<w]]), p24)]),
        ('2026live', 2026, [(lambda w: (pd.concat([p24, p25]) if two else p25), lambda w: pd.concat([p23, p24, p25]) if two else pd.concat([p23, p25]), plv)])]:
        base_fn, three_fn, test = folds[0]
        weeks = range(7,19) if season != 2026 else range(9,15)
        for vname, fn in [('current', base_fn), ('+2023', three_fn)]:
            out=[]
            for w in weeks:
                b = test[test.week==w].copy()
                if b.empty: continue
                a = fn(w); m = models(a, b, cols, pos, 20); b['pred'], b['p50'] = m['mean'], m['p50']
                b['p50'] = q50(a, b, cols, pos, Q50A.get(pos, 0.01)) if False else b['p50']
                out.append(b)
            P = pd.concat(out); P = P[topmask(P,pos)]; P = espn_join(P, season)
            Pe = P[P.espn.notna() & (P.espn>0)]
            res.append({'pos':pos,'test':tname,'variant':vname,'n':len(P),'mean_MAE':round((P.pred-P.fp).abs().mean(),3),'p50_MAE':round((P.p50-P.fp).abs().mean(),3),
                        'rank':round(P.groupby('week').apply(lambda g: spearmanr(g.pred,g.fp).correlation, include_groups=False).mean(),3),
                        'n_espn':len(Pe),'p50_vs_espn':round((Pe.p50-Pe.fp).abs().mean(),3),'espn':round((Pe.espn-Pe.fp).abs().mean(),3)})
        print(pos, tname, flush=True)
R=pd.DataFrame(res); pd.set_option('display.width',250)
print(R.to_string())
R.to_csv(ROOT/'results'/'three_season_experiment.csv', index=False)
