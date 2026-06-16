import os, sys, json, time
import numpy as np, pandas as pd
from routing_env import Params, greedy_solver, random_solver
from grounded_instances import make_grounded
from vf_modrl import VFMODRL, train, rollout, gen_batch
from nsga2_baseline import nsga2
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
TEST = list(range(20000, 20020))
ITERS = 1500

def eval_policy(pol, P, blind_beta):
    rows = []
    for s in TEST:
        T, insts = gen_batch(1, P, seed0=s, maker=make_grounded, blind_beta=blind_beta)
        R, _, info = rollout(pol, T, P, greedy=True)
        rows.append(dict(obj=float(-R[0]), served=float(info['served'][0]), cost=float(info['cost'][0]), risk=float(info['risk'][0]), emis=float(info['emis'][0])))
    return pd.DataFrame(rows)

def eval_baseline(fn, P):
    rows = []
    for s in TEST:
        inst = make_grounded(s, P=P)
        e = fn(inst)
        rows.append(dict(obj=float(e.obj), served=float(e.visited.sum()), cost=float(e.cost_n), risk=float(e.risk_n), emis=float(e.emis_n)))
    return pd.DataFrame(rows)

def eval_nsga(P):
    rows = []
    for s in TEST:
        inst = make_grounded(s, P=P)
        r = nsga2(inst, pop=40, gens=60, seed=0)
        rows.append(dict(obj=r['best_obj'], served=float(r['best_served']), cost=np.nan, risk=np.nan, emis=np.nan))
    return pd.DataFrame(rows)

def main():
    sys.stdout = open(os.path.join(RES, 'grounded_run.log'), 'w')
    t0 = time.time()
    out = []
    for hr in [500, 3000]:
        P = Params(HR_COEF=hr)
        print(f'\n######## grounded HR_COEF={hr} ########')
        print('training VF-MODRL (full, real beta)...')
        pol_full, _ = train(ITERS, 64, P=P, maker=make_grounded, blind_beta=False)
        print('training VF-MODRL (-vision, blinded beta)...')
        pol_blind, _ = train(ITERS, 64, P=P, maker=make_grounded, blind_beta=True)
        res = {'VF-MODRL (full)': eval_policy(pol_full, P, blind_beta=False), 'VF-MODRL (-vision)': eval_policy(pol_blind, P, blind_beta=True), 'NSGA-II': eval_nsga(P), 'greedy': eval_baseline(greedy_solver, P), 'random': eval_baseline(lambda i: random_solver(i, seed=0), P)}
        for m, df in res.items():
            out.append(dict(HR_COEF=hr, method=m, obj=df.obj.mean(), obj_std=df.obj.std(), served=df.served.mean(), risk=df.risk.mean()))
            print(f'  {m:20} obj={df.obj.mean():.3f}±{df.obj.std():.3f} served={df.served.mean():.1f} risk={df.risk.mean():.3f}')
        import torch
        torch.save(pol_full.state_dict(), os.path.join(RES, f'vf_grounded_hr{hr}.pt'))
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RES, 'grounded_comparison.csv'), index=False)
    print('\n=== GROUNDED COMPARISON ===')
    print(df.round(3).to_string(index=False))
    for hr in [500, 3000]:
        f = df[(df.HR_COEF == hr) & (df.method == 'VF-MODRL (full)')].obj.values[0]
        b = df[(df.HR_COEF == hr) & (df.method == 'VF-MODRL (-vision)')].obj.values[0]
        print(f'HR={hr}: vision improves objective by {100 * (b - f) / b:+.1f}% (full {f:.3f} vs -vision {b:.3f})')
    print(f'\nDONE ({(time.time() - t0) / 60:.1f} min) -> {RES}')
if __name__ == '__main__':
    main()
