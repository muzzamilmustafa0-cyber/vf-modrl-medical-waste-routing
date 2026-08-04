import os, sys, json, time, traceback
import numpy as np, torch
from scipy import stats
from routing_env import Params, RoutingEnv, greedy_solver, random_solver, make_instance
import grounded_instances as GI
from grounded_instances import make_grounded
from vf_modrl import VFMODRL, rollout, gen_batch, train
from nsga2_baseline import nsga2, decode_eval, served_order
import rl_baselines as RL
from milp_baseline import solve_milp
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
os.makedirs(RES, exist_ok=True)
OUT = os.path.join(RES, 'revision2.json')
LOG = os.path.join(RES, 'revision2_progress.log')
CKPT = os.path.join(RES, 'seeds')
os.makedirs(CKPT, exist_ok=True)
HR = 3000
N_SEEDS = 5
TEST = list(range(50000, 50040))
ITERS = 2000

def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    open(LOG, 'a', encoding='utf-8').write(line + '\n')

def load_out():
    if os.path.exists(OUT):
        return json.load(open(OUT, encoding='utf-8'))
    return {}

def save_out(d):
    json.dump(d, open(OUT, 'w', encoding='utf-8'), indent=2)

def ci95(a):
    a = np.asarray(a, float)
    m = a.mean()
    h = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
    return (float(m), float(h))

def rank_biserial(x, y):
    d = np.asarray(x) - np.asarray(y)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    wp = r[d > 0].sum()
    wm = r[d < 0].sum()
    return float((wp - wm) / (wp + wm))

def train_seed(seed):
    path = os.path.join(CKPT, f'vf_seed{seed}.pt')
    if os.path.exists(path):
        m = VFMODRL()
        m.load_state_dict(torch.load(path, map_location='cpu'))
        m.eval()
        return m
    log(f'training seed {seed} ({ITERS} iters)...')
    torch.manual_seed(seed)
    np.random.seed(seed)
    P = Params(HR_COEF=HR)
    pol, _ = train(iters=ITERS, B=64, P=P, maker=make_grounded)
    torch.save(pol.state_dict(), path)
    pol.eval()
    log(f'  seed {seed} done -> {path}')
    return pol

def vf_full_metrics(pol, seeds, P, maker=make_grounded):
    out = {k: [] for k in ['obj', 'cost', 'emis', 'risk', 'served', 'feas']}
    rts = []
    for s in seeds:
        T, _ = gen_batch(1, P, seed0=s, maker=maker)
        t0 = time.perf_counter()
        with torch.no_grad():
            R, _, info = rollout(pol, T, P, greedy=True)
        rts.append(time.perf_counter() - t0)
        out['obj'].append(float(-R[0]))
        out['cost'].append(float(info['cost'][0]) / 100000.0)
        out['emis'].append(float(info['emis'][0]) / 100.0)
        out['risk'].append(float(info['risk'][0]) / P.RISK_SCALE)
        out['served'].append(float(info['served'][0]))
        out['feas'].append(1.0 if float(info['mand_post'][0]) == 0 else 0.0)
    out['runtime'] = float(np.mean(rts))
    return {k: np.array(v) if isinstance(v, list) else v for k, v in out.items()}

def env_metrics_list(solver, P, seeds, maker=make_grounded, **kw):
    m = {k: [] for k in ['obj', 'cost', 'emis', 'risk', 'served', 'feas']}
    rts = []
    for s in seeds:
        inst = maker(seed=s, P=P)
        t0 = time.perf_counter()
        env = solver(inst, **kw)
        rts.append(time.perf_counter() - t0)
        m['obj'].append(float(env.obj))
        m['cost'].append(float(env.cost_n))
        m['emis'].append(float(env.emis_n))
        m['risk'].append(float(env.risk_n))
        m['served'].append(int(env.visited.sum()))
        m['feas'].append(0.0 if bool(getattr(env, 'infeasible', False)) else 1.0)
    m = {k: np.array(v) for k, v in m.items()}
    m['runtime'] = float(np.mean(rts))
    return m

def nsga_metrics(P, seeds, maker=make_grounded, pop=40, gens=60):
    m = {k: [] for k in ['obj', 'cost', 'emis', 'risk', 'served', 'feas']}
    rts = []
    for s in seeds:
        inst = maker(seed=s, P=P)
        t0 = time.perf_counter()
        res = nsga2(inst, pop=pop, gens=gens, seed=0)
        rts.append(time.perf_counter() - t0)
        comp, obj, infeas = decode_eval(inst, served_order(inst, res['best_genome']))
        m['obj'].append(float(obj))
        m['cost'].append(float(comp[0]))
        m['risk'].append(float(comp[1]))
        m['emis'].append(float(comp[2]))
        m['served'].append(int(res['best_served']))
        m['feas'].append(0.0 if infeas else 1.0)
    m = {k: np.array(v) for k, v in m.items()}
    m['runtime'] = float(np.mean(rts))
    return m

def rl_metrics(qnet, algo, P, seeds):
    m = {k: [] for k in ['obj', 'cost', 'emis', 'risk', 'served', 'feas']}
    for s in seeds:
        env, _ = RL.run_episode(qnet, P, s, eps=0.0, algo=algo)
        m['obj'].append(float(env.obj))
        m['cost'].append(float(env.cost_n))
        m['emis'].append(float(env.emis_n))
        m['risk'].append(float(env.risk_n))
        m['served'].append(int(env.visited.sum()))
        m['feas'].append(0.0 if bool(getattr(env, 'infeasible', False)) else 1.0)
    return {k: np.array(v) for k, v in m.items()}

def summ(m):
    d = {}
    for k in ['obj', 'cost', 'emis', 'risk', 'served', 'feas']:
        if k in m:
            mean, h = ci95(m[k])
            d[k] = {'mean': round(mean, 4), 'ci95': round(h, 4)}
    if 'runtime' in m:
        d['runtime_s'] = round(m['runtime'], 4)
    return d

def stage_stats(out):
    P = Params(HR_COEF=HR)
    pols = [train_seed(s) for s in range(N_SEEDS)]
    seed_obj = []
    per_seed = {}
    for si, pol in enumerate(pols):
        mm = vf_full_metrics(pol, TEST, P)
        seed_obj.append(mm['obj'].mean())
        per_seed[f'seed{si}'] = summ(mm)
    out['vf_training_seeds'] = {'per_seed': per_seed, 'obj_mean_over_seeds': round(float(np.mean(seed_obj)), 4), 'obj_sd_over_seeds': round(float(np.std(seed_obj, ddof=1)), 4)}
    save_out(out)
    log('stats: VF multiseed done')
    pol = pols[0]
    vf = vf_full_metrics(pol, TEST, P)
    gr = env_metrics_list(greedy_solver, P, TEST)
    rd = env_metrics_list(random_solver, P, TEST, seed=0)
    log('stats: greedy/random done; running NSGA (40 inst)...')
    ns = nsga_metrics(P, TEST)
    log('stats: NSGA done; training SARSA/DQN...')
    rl = {}
    for algo in ['sarsa', 'dqn']:
        try:
            q = RL.train_rl(algo, P, episodes=2500)
            rl[algo] = rl_metrics(q, algo, P, TEST)
            log(f'stats: {algo} done')
        except Exception as e:
            log(f'stats: {algo} FAILED {e}')
    methods = {'VF-MODRL': vf, 'NSGA-II': ns, 'greedy': gr, 'random': rd}
    for a in rl:
        methods[a.upper()] = rl[a]
    comp = {name: summ(m) for name, m in methods.items()}
    wil = {}
    for name, m in methods.items():
        if name == 'VF-MODRL':
            continue
        try:
            w, p = stats.wilcoxon(vf['obj'], m['obj'])
            wil[name] = {'W': float(w), 'p': float(p), 'median_diff': round(float(np.median(m['obj'] - vf['obj'])), 4), 'rank_biserial': round(rank_biserial(m['obj'], vf['obj']), 3)}
        except Exception as e:
            wil[name] = {'error': str(e)}
    out['method_comparison'] = comp
    out['wilcoxon_vs_vf'] = wil
    out['n_instances'] = len(TEST)
    save_out(out)
    log('stage_stats complete')

def stage_milp(out):
    Ps = Params(HR_COEF=HR, n_hosp=8, n_veh=2)
    rows = []
    for s in range(10):
        inst = make_instance(seed=90000 + s, P=Ps)
        t0 = time.perf_counter()
        r = solve_milp(inst, time_limit=30)
        st = time.perf_counter() - t0
        g = greedy_solver(inst).obj
        rows.append({'seed': 90000 + s, 'milp_obj': r.get('obj'), 'milp_served': r.get('served'), 'greedy_obj': float(g), 'solve_s': round(st, 2)})
    out['milp_small'] = {'n_hosp': 8, 'n_veh': 2, 'n_instances': 10, 'time_limit_s': 30, 'rows': rows}
    save_out(out)
    log('stage_milp complete')

def stage_scenarios(out):
    pol = train_seed(0)
    grid = []
    base = dict(n_hosp=49, n_veh=6, Q=2000.0)
    cells = []
    for nh in [20, 35, 49, 70]:
        cells.append({'n_hosp': nh})
    for q in [1500.0, 2500.0]:
        cells.append({'Q': q})
    for nv in [4, 8]:
        cells.append({'n_veh': nv})
    for dm in [0.8, 1.2]:
        cells.append({'demand_scale': dm})
    for cell in cells:
        p = dict(base)
        dm = cell.pop('demand_scale', 1.0)
        p.update(cell)
        P = Params(HR_COEF=HR, **{k: v for k, v in p.items()})
        seeds = list(range(60000, 60010))
        vf = {'obj': [], 'served': [], 'feas': []}
        gr = {'obj': [], 'served': [], 'feas': []}
        for s in seeds:
            inst = make_instance(seed=s, P=P)
            if dm != 1.0:
                inst.q_tilde[:] = inst.q_tilde * dm
            T, _ = gen_batch(1, P, seed0=s, maker=lambda seed=s, P=P: make_instance(seed=seed, P=P))
            with torch.no_grad():
                R, _, info = rollout(pol, T, P, greedy=True)
            vf['obj'].append(float(-R[0]))
            vf['served'].append(float(info['served'][0]))
            vf['feas'].append(1.0 if float(info['mand_post'][0]) == 0 else 0.0)
            e = greedy_solver(inst)
            gr['obj'].append(float(e.obj))
            gr['served'].append(int(e.visited.sum()))
            gr['feas'].append(0.0 if getattr(e, 'infeasible', False) else 1.0)
        grid.append({'cell': {**cell, **({'demand_scale': dm} if dm != 1.0 else {})}, 'VF_obj': round(float(np.mean(vf['obj'])), 3), 'VF_served': round(float(np.mean(vf['served'])), 1), 'VF_feas': round(float(np.mean(vf['feas'])), 3), 'greedy_obj': round(float(np.mean(gr['obj'])), 3), 'greedy_feas': round(float(np.mean(gr['feas'])), 3)})
        log(f'scenario {cell} done')
    out['scenario_grid'] = grid
    save_out(out)
    log('stage_scenarios complete')

def stage_robustness(out):
    pol = train_seed(0)
    P = Params(HR_COEF=HR)
    res = {'forecast_error': [], 'misclassification': [], 'missing_readings': []}
    for delta in [-0.2, -0.1, 0.0, 0.1, 0.2]:
        o, sv, fe = ([], [], [])
        for s in TEST:
            T, _ = gen_batch(1, P, seed0=s, maker=make_grounded)
            T['q'] = T['q'] * (1.0 + delta)
            with torch.no_grad():
                R, _, info = rollout(pol, T, P, greedy=True)
            o.append(float(-R[0]))
            sv.append(float(info['served'][0]))
            fe.append(1.0 if float(info['mand_post'][0]) == 0 else 0.0)
        res['forecast_error'].append({'delta': delta, 'obj': round(float(np.mean(o)), 3), 'served': round(float(np.mean(sv)), 1), 'feas': round(float(np.mean(fe)), 3)})
    for noise in [0.0, 0.1, 0.2, 0.3]:
        o, fe = ([], [])
        for s in TEST:
            T, _ = gen_batch(1, P, seed0=s, maker=make_grounded)
            rng = np.random.default_rng(s)
            pert = torch.tensor(1.0 + noise * rng.standard_normal(T['beta'].shape).astype('float32'))
            T['beta'] = (T['beta'] * pert.to(T['beta'].device)).clamp(0.05, 1.5)
            with torch.no_grad():
                R, _, info = rollout(pol, T, P, greedy=True)
            o.append(float(-R[0]))
            fe.append(1.0 if float(info['mand_post'][0]) == 0 else 0.0)
        res['misclassification'].append({'noise_sd': noise, 'obj': round(float(np.mean(o)), 3), 'feas': round(float(np.mean(fe)), 3)})
    for frac in [0.0, 0.1, 0.2, 0.3]:
        o, fe = ([], [])
        for s in TEST:
            T, _ = gen_batch(1, P, seed0=s, maker=make_grounded)
            rng = np.random.default_rng(s + 7)
            q = T['q'].clone()
            n = q.shape[1]
            mask = torch.tensor(rng.random(n) < frac)
            q[0, mask] = float(q[0].mean())
            T['q'] = q
            with torch.no_grad():
                R, _, info = rollout(pol, T, P, greedy=True)
            o.append(float(-R[0]))
            fe.append(1.0 if float(info['mand_post'][0]) == 0 else 0.0)
        res['missing_readings'].append({'missing_frac': frac, 'obj': round(float(np.mean(o)), 3), 'feas': round(float(np.mean(fe)), 3)})
    out['robustness'] = res
    save_out(out)
    log('stage_robustness complete')

def stage_ablation_feas(out):
    pol = train_seed(0)
    P = Params(HR_COEF=HR)
    configs = {'full': dict(blind_beta=False, naive=False, safe=True), '-vision': dict(blind_beta=True, naive=False, safe=True), '-forecast': dict(blind_beta=False, naive=True, safe=True), '-safety': dict(blind_beta=False, naive=False, safe=False)}
    rows = {}
    for name, cfg in configs.items():
        o, sv, mand, feas = ([], [], [], [])
        for s in TEST:
            T, _ = gen_batch(1, P, seed0=s, maker=make_grounded, blind_beta=cfg['blind_beta'])
            if cfg['naive']:
                T['q'] = torch.full_like(T['q'], float(T['q'].mean()))
            with torch.no_grad():
                R, _, info = rollout(pol, T, P, greedy=True, safe=cfg['safe'])
            o.append(float(-R[0]))
            sv.append(float(info['served'][0]))
            mand.append(float(info['mand_post'][0]))
            feas.append(1.0 if float(info['mand_post'][0]) == 0 else 0.0)
        rows[name] = {'obj': round(float(np.mean(o)), 3), 'served': round(float(np.mean(sv)), 2), 'mean_mandatory_postponed': round(float(np.mean(mand)), 3), 'feasible_rate': round(float(np.mean(feas)), 3), 'max_violations': int(np.max(mand))}
    out['ablation_feasibility'] = rows
    save_out(out)
    log('stage_ablation_feas complete')

def stage_manual_decomp(out):
    P = Params(HR_COEF=HR)
    inst = make_grounded(seed=1, P=P)

    def dist_of(env):
        return None
    envs = {}
    g = greedy_solver(inst)
    pol = train_seed(0)
    T, _ = gen_batch(1, P, seed0=1, maker=make_grounded)
    with torch.no_grad():
        R, _, info = rollout(pol, T, P, greedy=True)
    out['manual_decomposition_note'] = {'greedy_obj': round(float(g.obj), 3), 'greedy_served': int(g.visited.sum()), 'vf_obj': round(float(-R[0]), 3), 'vf_served': float(info['served'][0]), 'explanation': 'Staged decomposition reported in text; greedy serves all nearest-feasible, VF adds selective postponement + risk ordering.'}
    save_out(out)
    log('stage_manual_decomp complete')
STAGES = [('stats', stage_stats), ('milp', stage_milp), ('scenarios', stage_scenarios), ('robustness', stage_robustness), ('ablation_feas', stage_ablation_feas), ('manual_decomp', stage_manual_decomp)]

def main():
    log('=== revision2 experiments start ===')
    out = load_out()
    only = sys.argv[1:] if len(sys.argv) > 1 else None
    for name, fn in STAGES:
        if only and name not in only:
            continue
        if name in out.get('_done', []):
            log(f'skip {name} (done)')
            continue
        try:
            fn(out)
            out.setdefault('_done', []).append(name)
            save_out(out)
        except Exception as e:
            log(f'STAGE {name} FAILED: {e}\n{traceback.format_exc()}')
    log('=== revision2 experiments end ===')
if __name__ == '__main__':
    main()
