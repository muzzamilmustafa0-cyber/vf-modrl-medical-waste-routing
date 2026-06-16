import os, sys, json, time
import numpy as np, pandas as pd
from routing_env import Params, greedy_solver
from grounded_instances import make_grounded
from vf_modrl import train, rollout, gen_batch
from nsga2_baseline import nsga2
from milp_baseline import solve_milp
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
TEST = list(range(40000, 40015))
N, K, ITERS = (8, 3, 1200)

def main():
    sys.stdout = open(os.path.join(RES, 'milp_gap_run.log'), 'w')
    t0 = time.time()
    out = []
    for hr in [500, 3000]:
        P = Params(HR_COEF=hr, n_hosp=N, n_veh=K)
        print(f'\n######## small-instance gap, HR_COEF={hr} (n={N}) ########')
        pol, _ = train(ITERS, 64, P=P, maker=make_grounded)
        rows = []
        for s in TEST:
            T, _ = gen_batch(1, P, seed0=s, maker=make_grounded)
            R, _, _ = rollout(pol, T, P, greedy=True)
            inst = make_grounded(s, P=P)
            milp = solve_milp(inst, time_limit=90)
            g = greedy_solver(inst).obj
            nsg = nsga2(inst, pop=40, gens=60, seed=0)['best_obj']
            rows.append(dict(seed=s, VF=float(-R[0]), MILP=milp['obj'], greedy=g, NSGA=nsg, milp_status=milp['status']))
            print(f"  inst{s}: VF={-R[0]:.3f} MILP={milp['obj']:.3f}({milp['status']}) NSGA={nsg:.3f} greedy={g:.3f}")
        df = pd.DataFrame(rows)
        gap_vf = ((df.VF - df.MILP) / df.MILP * 100).mean()
        gap_ns = ((df.NSGA - df.MILP) / df.MILP * 100).mean()
        gap_gr = ((df.greedy - df.MILP) / df.MILP * 100).mean()
        out.append(dict(HR_COEF=hr, VF=df.VF.mean(), MILP=df.MILP.mean(), NSGA=df.NSGA.mean(), greedy=df.greedy.mean(), VF_gap_pct=gap_vf, NSGA_gap_pct=gap_ns, greedy_gap_pct=gap_gr))
        print(f'  ==> mean obj: VF={df.VF.mean():.3f} MILP={df.MILP.mean():.3f} NSGA={df.NSGA.mean():.3f} greedy={df.greedy.mean():.3f}')
        print(f'  ==> optimality gap: VF-MODRL {gap_vf:+.1f}%  |  NSGA-II {gap_ns:+.1f}%  |  greedy {gap_gr:+.1f}%')
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(RES, 'milp_gap.csv'), index=False)
    print('\n=== OPTIMALITY GAP SUMMARY (vs exact MILP) ===')
    print(res.round(3).to_string(index=False))
    print(f'\nDONE ({(time.time() - t0) / 60:.1f} min) -> {RES}')
if __name__ == '__main__':
    main()
