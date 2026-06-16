import os, numpy as np, pandas as pd, torch
from routing_env import Params, greedy_solver
from grounded_instances import make_grounded
from vf_modrl import VFMODRL, rollout, gen_batch
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
TEST = list(range(20000, 20020))

def load(hr):
    pol = VFMODRL()
    ck = os.path.join(RES, f'vf_grounded_hr{hr}.pt')
    if not os.path.exists(ck):
        ck = os.path.join(RES, f'vf_modrl_hr{hr}.pt')
    pol.load_state_dict(torch.load(ck, map_location='cpu'))
    pol.eval()
    return pol

def eval_vf(pol, P):
    o, s, inf = ([], [], [])
    for seed in TEST:
        T, _ = gen_batch(1, P, seed0=seed, maker=make_grounded)
        R, _, info = rollout(pol, T, P, greedy=True)
        o.append(float(-R[0]))
        s.append(float(info['served'][0]))
        inf.append(float(info['mand_post'][0] > 0))
    return (np.mean(o), np.mean(s), np.mean(inf))

def eval_greedy(P):
    o = [greedy_solver(make_grounded(seed, P=P)).obj for seed in TEST]
    return float(np.mean(o))

def main():
    pol = load(3000)
    rows = []
    for lam in [0.0, 0.5, 1.0, 2.0, 3.0]:
        P = Params(HR_COEF=3000, Lambda=lam)
        o, s, inf = eval_vf(pol, P)
        g = eval_greedy(P)
        rows.append(dict(Lambda=lam, VF_obj=o, VF_served=s, VF_infeasible=inf, greedy_obj=g))
        print(f'Lambda={lam}: VF obj={o:.3f} served={s:.1f} infeasible={inf:.2f} | greedy={g:.3f}')
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'sensitivity_lambda.csv'), index=False)
    rows = []
    for hr in [500, 1000, 1500, 2000, 3000, 4500, 6000]:
        P = Params(HR_COEF=hr)
        try:
            pol = load(hr)
        except Exception:
            pol = load(3000 if hr >= 2000 else 500)
        o, s, inf = eval_vf(pol, P)
        rows.append(dict(HR_COEF=hr, VF_obj=o, VF_served=s, VF_infeasible=inf))
        print(f'HR={hr}: VF obj={o:.3f} served={s:.1f} infeasible={inf:.2f}')
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'sensitivity_hr.csv'), index=False)
    print('saved sensitivity_lambda.csv, sensitivity_hr.csv')
if __name__ == '__main__':
    main()
