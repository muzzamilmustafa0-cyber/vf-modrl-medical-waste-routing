import os, sys, json, time
import numpy as np, torch
from scipy import stats
from routing_env import Params, greedy_solver, random_solver
import grounded_instances as GI
from grounded_instances import make_grounded
from vf_modrl import VFMODRL, rollout, gen_batch
from nsga2_baseline import nsga2
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
TEST = list(range(50000, 50040))
HR = 3000

def load_vf():
    for name in ['vf_grounded_hr3000.pt', 'vf_modrl_hr3000.pt']:
        p = os.path.join(RES, name)
        if os.path.exists(p):
            m = VFMODRL()
            m.load_state_dict(torch.load(p, map_location='cpu'))
            m.eval()
            return (m, name)
    raise FileNotFoundError('no trained VF checkpoint')

def ci95(a):
    a = np.asarray(a)
    m = a.mean()
    h = 1.96 * a.std(ddof=1) / np.sqrt(len(a))
    return (m, h)

def main():
    out = {}
    P = Params(HR_COEF=HR)
    pol, ck = load_vf()
    out['checkpoint'] = ck
    vf, gr, rd, ns = ([], [], [], [])
    vf_t, ns_t = ([], [])
    for s in TEST:
        T, insts = gen_batch(1, P, seed0=s, maker=make_grounded)
        t0 = time.perf_counter()
        with torch.no_grad():
            R, _, info = rollout(pol, T, P, greedy=True)
        vf_t.append(time.perf_counter() - t0)
        vf.append(float(-R[0]))
        gr.append(greedy_solver(insts[0]).obj)
        rd.append(random_solver(insts[0], seed=0).obj)
        t0 = time.perf_counter()
        ns.append(nsga2(insts[0], pop=40, gens=60, seed=0)['best_obj'])
        ns_t.append(time.perf_counter() - t0)
    vf, gr, rd, ns = map(np.array, (vf, gr, rd, ns))
    stat = {}
    for name, arr in [('VF-MODRL', vf), ('NSGA-II', ns), ('greedy', gr), ('random', rd)]:
        m, h = ci95(arr)
        stat[name] = {'mean': round(m, 3), 'sd': round(arr.std(ddof=1), 3), 'ci95': round(h, 3)}
    wilx = {}
    for name, arr in [('NSGA-II', ns), ('greedy', gr), ('random', rd)]:
        w, p = stats.wilcoxon(vf, arr)
        wilx[name] = {'W': float(w), 'p': float(p), 'median_diff': round(float(np.median(arr - vf)), 3)}
    out['n_instances'] = len(TEST)
    out['objective'] = stat
    out['wilcoxon_vf_vs'] = wilx
    out['runtime_s'] = {'VF-MODRL_inference': round(float(np.mean(vf_t)), 4), 'VF-MODRL_inference_sd': round(float(np.std(vf_t)), 4), 'NSGA-II_solve': round(float(np.mean(ns_t)), 3), 'speedup_x': round(float(np.mean(ns_t) / max(np.mean(vf_t), 1e-06)), 1)}
    base = dict(GI.SEVERITY)
    sens = []
    for infp in [0.6, 0.7, 0.8, 0.9, 1.0]:
        GI.SEVERITY = {'sharps': 1.0, 'infectious': infp, 'pathological': infp, 'general': 0.1}
        GI._PROF = None
        o, sv = ([], [])
        for s in TEST[:20]:
            T, _ = gen_batch(1, P, seed0=s, maker=make_grounded)
            with torch.no_grad():
                R, _, info = rollout(pol, T, P, greedy=True)
            o.append(float(-R[0]))
            sv.append(float(info['served'][0]))
        sens.append({'infectious_pathological_severity': infp, 'obj': round(float(np.mean(o)), 3), 'served': round(float(np.mean(sv)), 1)})
    GI.SEVERITY = base
    GI._PROF = None
    out['severity_sensitivity'] = sens
    json.dump(out, open(os.path.join(RES, 'revision_stats.json'), 'w'), indent=2)
    print(json.dumps(out, indent=2))
if __name__ == '__main__':
    main()
