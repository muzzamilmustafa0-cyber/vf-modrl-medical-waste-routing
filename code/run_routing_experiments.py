import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from routing_env import Params, make_instance, greedy_solver, random_solver
from vf_modrl import VFMODRL, train, rollout, gen_batch
from nsga2_baseline import nsga2
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
os.makedirs(RES, exist_ok=True)
HR_LIST = [500, 1500, 3000, 6000]
TEST = list(range(10000, 10020))
ITERS = 1500

class Tee:

    def __init__(s, p):
        s.f = open(p, 'w', encoding='utf-8')
        s.o = sys.__stdout__

    def write(s, x):
        s.f.write(x)
        s.o.write(x)
        s.f.flush()

    def flush(s):
        s.f.flush()
        s.o.flush()

def eval_all(P, pol):
    rows = []
    for s in TEST:
        T, insts = gen_batch(1, P, seed0=s)
        inst = insts[0]
        R, _, info = rollout(pol, T, P, greedy=True)
        rows.append(dict(method='VF-MODRL', seed=s, obj=float(-R[0]), served=float(info['served'][0]), mand_post=float(info['mand_post'][0])))
        for nm, fn in [('greedy', greedy_solver), ('random', lambda i: random_solver(i, seed=0))]:
            e = fn(inst)
            rows.append(dict(method=nm, seed=s, obj=float(e.obj), served=float(e.visited.sum()), mand_post=float((~e.visited & inst.mandatory).sum())))
        nr = nsga2(inst, pop=40, gens=60, seed=0)
        rows.append(dict(method='NSGA-II', seed=s, obj=nr['best_obj'], served=float(nr['best_served']), mand_post=0.0))
    return rows

def main():
    sys.stdout = Tee(os.path.join(RES, 'run.log'))
    t0 = time.time()
    all_rows = []
    for hr in HR_LIST:
        P = Params(HR_COEF=hr)
        print(f'\n######## HR_COEF={hr} : training VF-MODRL ({ITERS} iters) ########')
        pol, hist = train(iters=ITERS, B=64, P=P)
        print(f'-- evaluating all methods on {len(TEST)} held-out instances --')
        rows = eval_all(P, pol)
        for r in rows:
            r['HR_COEF'] = hr
        all_rows += rows
        import pandas as pd
        d = pd.DataFrame(rows).groupby('method').agg(obj=('obj', 'mean'), served=('served', 'mean')).round(3)
        print(d.to_string())
        torch_path = os.path.join(RES, f'vf_modrl_hr{hr}.pt')
        import torch
        torch.save(pol.state_dict(), torch_path)
    import pandas as pd
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(RES, 'raw_results.csv'), index=False)
    summ = df.groupby(['HR_COEF', 'method']).agg(obj=('obj', 'mean'), obj_std=('obj', 'std'), served=('served', 'mean'), infeasible=('mand_post', lambda x: float((x > 0).mean()))).round(3)
    summ.to_csv(os.path.join(RES, 'comparison.csv'))
    json.dump(all_rows, open(os.path.join(RES, 'experiments.json'), 'w'), indent=2)
    print('\n=== COMPARISON (mean obj | served | infeasible-rate) ===')
    print(summ.to_string())
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for m, g in df.groupby('method'):
        gg = g.groupby('HR_COEF').agg(obj=('obj', 'mean'), served=('served', 'mean'))
        ax.plot(gg['served'], gg['obj'], 'o-', label=m)
    ax.set_xlabel('hospitals served / period')
    ax.set_ylabel('scalarised objective (lower=better)')
    ax.set_title('Selective routing: objective vs service level')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'pareto.png'), dpi=150)
    print(f'\nDONE ({(time.time() - t0) / 60:.1f} min). saved -> {RES}')
if __name__ == '__main__':
    main()
