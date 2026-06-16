import os, sys, json, time, argparse
import numpy as np, torch, torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from routing_env import Params, make_instance, greedy_solver, random_solver
from vf_modrl import Encoder, gen_batch
from nsga2_baseline import nsga2
DEV = 'cpu'
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
HR_MIN, HR_MAX = (500.0, 6000.0)
TEST = list(range(10000, 10020))
torch.manual_seed(0)
np.random.seed(0)

def hr_to_pref(hr):
    return (np.log(hr) - np.log(HR_MIN)) / (np.log(HR_MAX) - np.log(HR_MIN))

class PrefVFMODRL(nn.Module):

    def __init__(s, dim=128, heads=8, layers=2):
        super().__init__()
        s.dim = dim
        s.enc = Encoder(9, dim, heads, layers)
        s.ctx = nn.Linear(dim * 2 + 2, dim)
        s.stop = nn.Parameter(torch.randn(dim) * 0.1)
        s.q = nn.Linear(dim, dim)
        s.k = nn.Linear(dim, dim)

    def encode(s, F):
        s.h = s.enc(F)
        s.g = s.h.mean(1)
        return s.h

    def step_logits(s, cur_idx, load_frac, pref, feas_mask):
        B, M, dim = s.h.shape
        cur_emb = s.h[torch.arange(B), cur_idx]
        c = torch.cat([s.g, cur_emb, load_frac[:, None], pref[:, None]], -1)
        qv = s.q(s.ctx(c))[:, None, :]
        keys = s.k(s.h)
        stop_k = s.k(s.stop)[None, None, :].expand(B, 1, dim)
        keys = torch.cat([keys, stop_k], 1)
        logits = (qv * keys).sum(-1) / dim ** 0.5
        return logits.masked_fill(~feas_mask, -1000000000.0)

def rollout(policy, T, hr_vec, P, greedy=False):
    B, n, M = (T['F'].shape[0], T['n'], T['M'])
    pref = torch.tensor((np.log(hr_vec) - np.log(HR_MIN)) / (np.log(HR_MAX) - np.log(HR_MIN)), dtype=torch.float32, device=DEV)
    hr = torch.tensor(hr_vec, dtype=torch.float32, device=DEV)
    policy.encode(T['F'])
    visited = torch.zeros(B, n, dtype=torch.bool, device=DEV)
    load = torch.zeros(B, device=DEV)
    cur = torch.zeros(B, dtype=torch.long, device=DEV)
    used = torch.zeros(B, device=DEV)
    cost = torch.zeros(B, device=DEV)
    risk = torch.zeros(B, device=DEV)
    emis = torch.zeros(B, device=DEV)
    done = torch.zeros(B, dtype=torch.bool, device=DEV)
    logp_sum = torch.zeros(B, device=DEV)
    ar = torch.arange(B, device=DEV)
    TREAT = n + 1
    STOP = M
    q, d, tau, Bc, W0, beta, mand = (T['q'], T['d'], T['tau'], T['B'], T['W0'], T['beta'], T['mand'])
    mandb = mand.bool()
    for _ in range(4 * n):
        if done.all():
            break
        feas = torch.zeros(B, M + 1, dtype=torch.bool, device=DEV)
        feas[:, 1:n + 1] = ~visited & (load[:, None] + q <= P.Q)
        feas[:, TREAT] = load > 0
        mand_unv = (mandb & ~visited).any(1)
        feas[:, STOP] = (cur == 0) & (load == 0) & ~mand_unv
        nf = feas.sum(1) == 0
        feas[nf, TREAT] = load[nf] > 0
        feas[feas.sum(1) == 0, STOP] = True
        feas[done] = False
        feas[done, STOP] = True
        logits = policy.step_logits(cur, load / P.Q, pref, feas)
        probs = torch.softmax(logits, -1)
        a = probs.argmax(-1) if greedy else torch.multinomial(probs, 1).squeeze(1)
        lp = torch.log_softmax(logits, -1)[ar, a]
        logp_sum = logp_sum + torch.where(done, torch.zeros_like(lp), lp)
        act_stop = a == STOP
        act_treat = a == TREAT
        act_hosp = (a >= 1) & (a <= n)
        nxt = a.clamp(max=TREAT)
        move = ~act_stop & ~done
        dd = d[ar, cur, nxt]
        tt = tau[ar, cur, nxt]
        cost = cost + torch.where(move, P.c_km * dd, torch.zeros_like(dd))
        emis = emis + torch.where(move, P.eta0 * dd + P.eta1 * load * dd, torch.zeros_like(dd))
        risk = risk + torch.where(move, P.rho * load * tt, torch.zeros_like(tt))
        hv = act_hosp & ~done
        idx = (nxt - 1).clamp(0, n - 1)
        load = load + torch.where(hv, q[ar, idx], torch.zeros_like(load))
        visited[ar[hv], idx[hv]] = True
        cur = torch.where(hv, nxt, cur)
        tv = act_treat & ~done
        cost = cost + torch.where(tv, P.theta * load + P.C_fixed + P.c_km * d[ar, TREAT, 0], torch.zeros_like(load))
        emis = emis + torch.where(tv, P.eta0 * d[ar, TREAT, 0], torch.zeros_like(load))
        load = torch.where(tv, torch.zeros_like(load), load)
        cur = torch.where(tv, torch.zeros_like(cur), cur)
        used = used + tv.float()
        done = done | act_stop | (used >= P.n_veh)
    post = (~visited).float()
    hr_raw = (beta * (W0 + q) / Bc * post).sum(1)
    mand_post = (mandb.float() * post).sum(1)
    total_risk = risk + hr * hr_raw
    w = P.w
    obj = w[0] * cost / 100000.0 + w[1] * total_risk / P.RISK_SCALE + w[2] * emis / 100.0 + 50.0 * mand_post
    return (-obj, logp_sum, {'served': visited.float().sum(1), 'mand_post': mand_post})

def train(iters, B, P):
    pol = PrefVFMODRL().to(DEV)
    opt = torch.optim.Adam(pol.parameters(), 0.0001)
    t0 = time.time()
    hist = []
    for it in range(iters):
        T, _ = gen_batch(B, P, seed0=np.random.randint(1000000))
        hr_vec = np.exp(np.random.uniform(np.log(HR_MIN), np.log(HR_MAX), B))
        R, logp, info = rollout(pol, T, hr_vec, P, greedy=False)
        with torch.no_grad():
            Rb, _, _ = rollout(pol, T, hr_vec, P, greedy=True)
        loss = -((R - Rb).detach() * logp).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
        if it % 100 == 0:
            hist.append({'it': it, 'obj': float((-R).mean()), 'served': float(info['served'].mean())})
            print(f"it{it:4d} obj={(-R).mean():.2f} served={info['served'].mean():.1f} ({time.time() - t0:.0f}s)")
    return (pol, hist)

def evaluate(pol, P):
    rows = []
    for hr in [500, 1500, 3000, 6000]:
        for s in TEST:
            T, insts = gen_batch(1, P, seed0=s)
            with torch.no_grad():
                R, _, info = rollout(pol, T, np.array([hr], float), P, greedy=True)
            rows.append({'HR_COEF': hr, 'method': 'PrefVF-MODRL', 'seed': s, 'obj': float(-R[0]), 'served': float(info['served'][0])})
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=4000)
    ap.add_argument('--batch', type=int, default=64)
    args = ap.parse_args()
    P = Params()
    sys.stdout = open(os.path.join(RES, 'pref_run.log'), 'w')
    print(f'training preference-conditioned VF-MODRL ({args.iters} iters)')
    pol, hist = train(args.iters, args.batch, P)
    torch.save(pol.state_dict(), os.path.join(RES, 'pref_vf_modrl.pt'))
    rows = evaluate(pol, P)
    import pandas as pd
    df = pd.DataFrame(rows)
    summ = df.groupby('HR_COEF').agg(obj=('obj', 'mean'), served=('served', 'mean')).round(3)
    prior = pd.read_csv(os.path.join(RES, 'comparison.csv'))
    print('\n=== PrefVF-MODRL (single policy) across operating points ===')
    print(summ.to_string())
    print('\n=== prior per-HR VF-MODRL + NSGA-II (for reference) ===')
    print(prior[prior.method.isin(['VF-MODRL', 'NSGA-II', 'greedy'])].to_string(index=False))
    df.to_csv(os.path.join(RES, 'pref_results.csv'), index=False)
    json.dump({'history': hist}, open(os.path.join(RES, 'pref_train.json'), 'w'), indent=2)
    print('\nsaved -> pref_results.csv, pref_vf_modrl.pt')
if __name__ == '__main__':
    main()
