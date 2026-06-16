import os, sys, time
from functools import partial
import numpy as np, pandas as pd
from routing_env import Params
from grounded_instances import make_grounded
from vf_modrl import train, rollout, gen_batch
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
TEST = list(range(20000, 20020))
ITERS = 1500
HR = 3000
CONFIGS = {'full': dict(maker=make_grounded, blind_beta=False, safe=True), '-vision': dict(maker=make_grounded, blind_beta=True, safe=True), '-forecast': dict(maker=partial(make_grounded, forecast_mape=0.13), blind_beta=False, safe=True), '-safety': dict(maker=make_grounded, blind_beta=False, safe=False)}

def eval_cfg(pol, P, cfg):
    objs, served, risk, infeas = ([], [], [], [])
    for s in TEST:
        T, _ = gen_batch(1, P, seed0=s, maker=cfg['maker'], blind_beta=cfg['blind_beta'])
        R, _, info = rollout(pol, T, P, greedy=True, safe=cfg['safe'])
        objs.append(float(-R[0]))
        served.append(float(info['served'][0]))
        risk.append(float(info['risk'][0]))
        infeas.append(float(info['mand_post'][0] > 0))
    return (np.mean(objs), np.mean(served), np.mean(risk), np.mean(infeas))

def main():
    sys.stdout = open(os.path.join(RES, 'ablations_run.log'), 'w')
    P = Params(HR_COEF=HR)
    t0 = time.time()
    rows = []
    for name, cfg in CONFIGS.items():
        print(f'\n## training VF-MODRL [{name}] ...')
        pol, _ = train(ITERS, 64, P=P, maker=cfg['maker'], blind_beta=cfg['blind_beta'], safe=cfg['safe'])
        obj, sv, rk, inf = eval_cfg(pol, P, cfg)
        rows.append(dict(config=name, obj=obj, served=sv, risk=rk, infeasible_rate=inf))
        print(f'  [{name}] obj={obj:.3f} served={sv:.1f} risk={rk:.0f} infeasible={inf:.2f}')
    df = pd.DataFrame(rows)
    full_obj = df.loc[df.config == 'full', 'obj'].values[0]
    df['delta_vs_full_pct'] = (df['obj'] - full_obj) / full_obj * 100
    df.to_csv(os.path.join(RES, 'ablations.csv'), index=False)
    print('\n=== ABLATION STUDY (HR=3000) ===')
    print(df.round(3).to_string(index=False))
    print('\n(positive delta = removing that component HURTS the objective => component helps)')
    print(f'\nDONE ({(time.time() - t0) / 60:.1f} min)')
if __name__ == '__main__':
    main()
