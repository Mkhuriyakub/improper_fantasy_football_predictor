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
    for c in ('touches_last','targets_last','snap_last','snap_trend','fp_std_l3'):
        if c not in d: d[c] = np.nan
    d['exp_touches'] = d.touch_share_l3.fillna(0) * d.off_plays_pg
    d['exp_carries'] = d.carry_share_l3.fillna(0) * d.off_plays_pg * d.off_neutral_run_rate
    d['exp_targets'] = d.target_share_l3.fillna(0) * d.off_dropbacks_pg
    d['share_x_total_rb'] = d.touch_share_l3.fillna(0) * d.implied_total
    d['share_x_total_wr'] = d.target_share_l3.fillna(0) * d.implied_total
    d['air_x_db'] = d.air_share_l3.fillna(0) * d.off_dropbacks_pg
    d['rz_x_total'] = d.rz_share.fillna(0) * d.implied_total
    d['share_x_pass_epa'] = d.target_share_l3.fillna(0) * d.off_pass_epa
    d['share_x_qb_epa'] = d.target_share_l3.fillna(0) * d.qb_epa.fillna(0)
    d['share_x_eff'] = d.target_share_l3.fillna(0) * d.exp_pass_fp.fillna(d.exp_pass_fp.median()) if 'exp_pass_fp' in d else 0.0
    d['share_x_pass_sr'] = d.target_share_l3.fillna(0) * d.off_pass_sr
    d['air_x_total'] = d.air_share_l3.fillna(0) * d.implied_total
    d['share_x_newqb'] = d.target_share_l3.fillna(0) * d.new_starter.fillna(0)
    d['share_x_defqb'] = d.target_share_l3.fillna(0) * d.def_qb_delta.fillna(0)
    d['share_x_pressure'] = d.target_share_l3.fillna(0) * d.opp_def_pressure_rate
    d['att_x_eff'] = d.attempts_l3.fillna(0) * d.eff_epa.fillna(0) if 'eff_epa' in d else 0.0
    d['db_x_total'] = d.off_dropbacks_pg * d.implied_total
    return d
tr25d, tr24d, lived = derive(tr25), derive(tr24), derive(live)
CANDS = {'WR': {'+share_x_pass_epa':['share_x_pass_epa'], '+share_x_qb_epa':['share_x_qb_epa'], '+share_x_eff':['share_x_eff'], '+share_x_pass_sr':['share_x_pass_sr'], '+air_x_total':['air_x_total'],
                '+share_x_newqb':['share_x_newqb'], '+share_x_defqb':['share_x_defqb'], '+share_x_pressure':['share_x_pressure'], '+exp_targets':['exp_targets'], '+all_pass':['share_x_pass_epa','share_x_eff','air_x_total','share_x_newqb']},
         'TE': {'+share_x_pass_epa':['share_x_pass_epa'], '+share_x_eff':['share_x_eff'], '+share_x_newqb':['share_x_newqb'], '+share_x_defqb':['share_x_defqb']},
         'QB': {'+att_x_eff':['att_x_eff'], '+db_x_total':['db_x_total'], '+both':['att_x_eff','db_x_total']}}
res = []
for pos in ['WR','TE','QB']:
    grp = GROUPS[pos]; base = grp['usage'] if pos == 'TE' else grp['usage']+grp['environment']
    p25, p24, plv = prep(tr25d,pos), prep(tr24d,pos), prep(lived,pos)
    tests = {'2025wf': [(pd.concat([p24, p25[p25.week<w]]), p25[p25.week==w]) for w in range(7,19)],
             '2024wf': [(pd.concat([p25, p24[p24.week<w]]), p24[p24.week==w]) for w in range(7,19)],
             '2026live': [(pd.concat([p24,p25]), plv[plv.week==w]) for w in range(11,15)]}
    variants = {'base': base, **{k: base+v for k,v in CANDS[pos].items()}}
    for tname, folds in tests.items():
        for vname, cols in variants.items():
            out = []
            for a, b in folds:
                if b.empty: continue
                b = b.copy(); m = models(a, b, cols, pos, 20); b['pred'], b['p50'] = m['mean'], m['p50']; out.append(b)
            P = pd.concat(out); P = P[topmask(P,pos)]
            res.append({'pos':pos,'variant':vname,'test':tname,'mean_MAE':round((P.pred-P.fp).abs().mean(),3),'p50_MAE':round((P.p50-P.fp).abs().mean(),3),
                        'rank':round(P.groupby('week').apply(lambda g: spearmanr(g.pred,g.fp).correlation, include_groups=False).mean(),3)})
        print(pos, tname, flush=True)
R = pd.DataFrame(res); pd.set_option('display.width', 250)
for pos in ['WR','TE','QB']:
    print(pos); print(R[R.pos==pos].pivot_table(index='variant', columns='test', values=['mean_MAE','p50_MAE','rank']).round(3).to_string())
R.to_csv(ROOT/'results'/'feature_sweep_experiment_pass.csv', index=False)
