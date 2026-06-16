import os, time, argparse, json
import numpy as np, torch, torch.nn as nn
from routing_env import Params, make_instance, greedy_solver
DEV = 'cpu'
torch.manual_seed(0)
np.random.seed(0)

def gen_batch(B, P: Params, seed0=0, maker=make_instance, blind_beta=False):
    insts = [maker(seed0 + b, P=P) for b in range(B)]
    n = P.n_hosp
    M = n + 2
    coords = np.stack([I.coords for I in insts])
    d = np.stack([I.d for I in insts])
    tau = np.stack([I.tau for I in insts])
    q = np.stack([I.q_tilde for I in insts])
    W0 = np.stack([I.W0 for I in insts])
    Bc = np.stack([I.B for I in insts])
    beta = np.stack([I.beta for I in insts])
    mand = np.stack([I.mandatory for I in insts]).astype(np.float32)
    F = np.zeros((B, M, 9), np.float32)
    F[:, :, 0:2] = coords / 25.0
    F[:, 1:n + 1, 2] = q / 600.0
    F[:, 1:n + 1, 3] = beta.mean() if blind_beta else beta
    F[:, 1:n + 1, 4] = (W0 + q) / Bc
    F[:, 1:n + 1, 5] = q / Bc
    F[:, 1:n + 1, 6] = mand
    F[:, 0, 7] = 1.0
    F[:, n + 1, 8] = 1.0
    t = lambda x: torch.tensor(x, device=DEV, dtype=torch.float32)
    T = {'F': t(F), 'd': t(d), 'tau': t(tau), 'q': t(q), 'W0': t(W0), 'B': t(Bc), 'beta': t(beta), 'mand': t(mand), 'n': n, 'M': M}
    return (T, insts)

class Encoder(nn.Module):

    def __init__(s, fdim=9, dim=128, heads=8, layers=2):
        super().__init__()
        s.inp = nn.Linear(fdim, dim)
        s.layers = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, dim * 2, batch_first=True, dropout=0.0) for _ in range(layers)])

    def forward(s, F):
        h = s.inp(F)
        for L in s.layers:
            h = L(h)
        return h

class VFMODRL(nn.Module):

    def __init__(s, dim=128, heads=8, layers=2):
        super().__init__()
        s.dim = dim
        s.enc = Encoder(9, dim, heads, layers)
        s.ctx = nn.Linear(dim * 2 + 1, dim)
        s.stop = nn.Parameter(torch.randn(dim) * 0.1)
        s.q = nn.Linear(dim, dim)
        s.k = nn.Linear(dim, dim)

    def encode(s, F):
        s.h = s.enc(F)
        s.g = s.h.mean(1)
        return s.h

    def step_logits(s, cur_idx, load_frac, feas_mask):
        B, M, dim = s.h.shape
        cur_emb = s.h[torch.arange(B), cur_idx]
        c = torch.cat([s.g, cur_emb, load_frac[:, None]], -1)
        qv = s.q(s.ctx(c))[:, None, :]
        keys = s.k(s.h)
        stop_k = s.k(s.stop)[None, None, :].expand(B, 1, dim)
        keys = torch.cat([keys, stop_k], 1)
        logits = (qv * keys).sum(-1) / dim ** 0.5
        logits = logits.masked_fill(~feas_mask, -1000000000.0)
        return logits

def rollout(policy, T, P: Params, greedy=False, safe=True):
    B, n, M = (T['F'].shape[0], T['n'], T['M'])
    dev = DEV
    policy.encode(T['F'])
    visited = torch.zeros(B, n, dtype=torch.bool, device=dev)
    load = torch.zeros(B, device=dev)
    cur = torch.zeros(B, dtype=torch.long, device=dev)
    used = torch.zeros(B, device=dev)
    cost = torch.zeros(B, device=dev)
    risk = torch.zeros(B, device=dev)
    emis = torch.zeros(B, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    logp_sum = torch.zeros(B, device=dev)
    ar = torch.arange(B, device=dev)
    TREAT = n + 1
    STOP = M
    q, d, tau, Bc, W0, beta, mand = (T['q'], T['d'], T['tau'], T['B'], T['W0'], T['beta'], T['mand'])
    mandb = mand.bool()
    max_steps = 4 * n
    for _ in range(max_steps):
        if done.all():
            break
        feas = torch.zeros(B, M + 1, dtype=torch.bool, device=dev)
        hosp_fits = ~visited & (load[:, None] + q <= P.Q)
        feas[:, 1:n + 1] = hosp_fits
        feas[:, TREAT] = load > 0
        mand_unv = (mandb & ~visited).any(1)
        feas[:, STOP] = (cur == 0) & (load == 0) & (~mand_unv | (not safe))
        none_feas = feas.sum(1) == 0
        feas[none_feas, TREAT] = load[none_feas] > 0
        feas[feas.sum(1) == 0, STOP] = True
        feas[done] = False
        feas[done, STOP] = True
        logits = policy.step_logits(cur, load / P.Q, feas)
        probs = torch.softmax(logits, -1)
        if greedy:
            a = probs.argmax(-1)
        else:
            a = torch.multinomial(probs, 1).squeeze(1)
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
        idx = (nxt - 1).clamp(min=0, max=n - 1)
        addq = torch.where(hv, q[ar, idx], torch.zeros_like(load))
        load = load + addq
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
    hr = (beta * (W0 + q) / Bc * post).sum(1)
    mand_post = (mandb.float() * post).sum(1)
    total_risk = risk + P.HR_COEF * hr
    w = P.w
    obj = w[0] * cost / 100000.0 + w[1] * total_risk / P.RISK_SCALE + w[2] * emis / 100.0 + 50.0 * mand_post
    return (-obj, logp_sum, {'cost': cost, 'risk': total_risk, 'emis': emis, 'served': visited.float().sum(1), 'mand_post': mand_post})

def train(iters=2000, B=64, lr=0.0001, P: Params=None, maker=make_instance, blind_beta=False, safe=True):
    P = P or Params()
    pol = VFMODRL().to(DEV)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    hist = []
    t0 = time.time()
    for it in range(iters):
        T, _ = gen_batch(B, P, seed0=np.random.randint(0, 1000000), maker=maker, blind_beta=blind_beta)
        R, logp, info = rollout(pol, T, P, greedy=False, safe=safe)
        with torch.no_grad():
            Rb, _, _ = rollout(pol, T, P, greedy=True, safe=safe)
        loss = -((R - Rb).detach() * logp).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
        if it % 50 == 0:
            hist.append({'it': it, 'obj': float((-R).mean()), 'served': float(info['served'].mean()), 'mand_post': float(info['mand_post'].mean())})
            print(f"it{it:4d} obj={(-R).mean():.2f} served={info['served'].mean():.1f}/{P.n_hosp} mand_post={info['mand_post'].mean():.2f} ({time.time() - t0:.0f}s)")
    return (pol, hist)

def evaluate(pol, P: Params, n_test=50):
    rl_obj, gr_obj, rl_served = ([], [], [])
    for s in range(n_test):
        T, insts = gen_batch(1, P, seed0=10000 + s)
        with torch.no_grad():
            R, _, info = rollout(pol, T, P, greedy=True)
        rl_obj.append(float(-R[0]))
        rl_served.append(float(info['served'][0]))
        gr_obj.append(greedy_solver(insts[0]).obj)
    rl, gr = (np.array(rl_obj), np.array(gr_obj))
    print(f'\n=== VF-MODRL vs greedy on {n_test} held-out instances ===')
    print(f'VF-MODRL obj {rl.mean():.2f}±{rl.std():.2f} | served {np.mean(rl_served):.1f}/{P.n_hosp}')
    print(f'greedy   obj {gr.mean():.2f}±{gr.std():.2f}')
    print(f'improvement: {100 * (gr.mean() - rl.mean()) / gr.mean():+.1f}%')
    return {'rl_mean': float(rl.mean()), 'greedy_mean': float(gr.mean()), 'improve_pct': float(100 * (gr.mean() - rl.mean()) / gr.mean())}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--hr_coef', type=float, default=Params.HR_COEF)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    P = Params(HR_COEF=args.hr_coef)
    if args.smoke:
        T, insts = gen_batch(4, P)
        pol = VFMODRL()
        R, logp, info = rollout(pol, T, P, greedy=True)
        print('smoke: greedy-decode rollout')
        print('  obj:', (-R).round().tolist())
        print('  served:', info['served'].tolist(), '/', P.n_hosp)
        print('  mandatory_postponed:', info['mand_post'].tolist(), '(should be 0)')
        print('  cost/risk/emis:', info['cost'].round().tolist(), info['risk'].round().tolist(), info['emis'].round().tolist())
        return
    pol, hist = train(args.iters, args.batch, P=P)
    res = evaluate(pol, P)
    out = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
    os.makedirs(out, exist_ok=True)
    torch.save(pol.state_dict(), os.path.join(out, 'vf_modrl.pt'))
    json.dump({'history': hist, 'eval': res}, open(os.path.join(out, 'vf_modrl_train.json'), 'w'), indent=2)
    print('\nsaved ->', out)
if __name__ == '__main__':
    main()
