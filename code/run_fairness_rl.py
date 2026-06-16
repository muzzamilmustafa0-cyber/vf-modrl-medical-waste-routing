import os, sys, numpy as np, pandas as pd
from routing_env import Params, greedy_solver
from grounded_instances import make_grounded
from vf_modrl import train as vf_train, rollout, gen_batch
from rl_baselines import train_rl, evaluate as rl_eval
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
TEST = list(range(30000, 30015))

def eval_vf(pol, P):
    o, s = ([], [])
    for seed in TEST:
        T, _ = gen_batch(1, P, seed0=seed, maker=make_grounded)
        R, _, info = rollout(pol, T, P, greedy=True)
        o.append(float(-R[0]))
        s.append(float(info['served'][0]))
    return (np.mean(o), np.mean(s))

def main():
    sys.stdout = open(os.path.join(RES, 'fairness_rl_run.log'), 'w')
    rows = []
    for n, k in [(15, 2), (49, 6)]:
        P = Params(HR_COEF=3000, n_hosp=n, n_veh=k)
        print(f'\n#### problem size n={n} ####')
        for algo in ['sarsa', 'dqn']:
            q = train_rl(algo, P, episodes=2500)
            o, sv = rl_eval(q, P, TEST)
            rows.append(dict(n=n, method=algo.upper(), obj=float(o.mean()), served=float(sv.mean())))
            print(f'  {algo.upper()}: obj={o.mean():.3f} served={sv.mean():.1f}/{n}')
        pol, _ = vf_train(1200, 64, P=P, maker=make_grounded)
        o, sv = eval_vf(pol, P)
        rows.append(dict(n=n, method='VF-MODRL', obj=o, served=sv))
        g = np.mean([greedy_solver(make_grounded(s, P=P)).obj for s in TEST])
        rows.append(dict(n=n, method='greedy', obj=float(g), served=float(n)))
        print(f'  VF-MODRL: obj={o:.3f} served={sv:.1f} | greedy: obj={g:.3f}')
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, 'fairness_rl.csv'), index=False)
    print('\n=== FAIRNESS: RL methods small (n=15) vs large (n=49) ===')
    print(df.round(3).to_string(index=False))
if __name__ == '__main__':
    main()
