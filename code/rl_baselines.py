import os, sys, json, time, random
import numpy as np, torch, torch.nn as nn
from collections import deque
from routing_env import Params, RoutingEnv, greedy_solver
from grounded_instances import make_grounded
DEV = 'cpu'
torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
FEAT = 9

def act_feat(env, inst, a):
    P = inst.P
    cur = env.cur
    n = inst.n
    TREAT = inst.treat
    STOP = n + 1
    load, vis = (env.load / P.Q, env.visited.mean())
    if a == STOP:
        return np.array([0, 0, 0, 0, 0, load, vis, 0, 1], np.float32)
    if a == TREAT:
        return np.array([inst.d[cur, TREAT] / 25, 0, 0, 0, 0, load, vis, 1, 0], np.float32)
    i = a - 1
    fill = (inst.W0[i] + inst.q_tilde[i]) / inst.B[i]
    return np.array([inst.d[cur, a] / 25, inst.q_tilde[i] / P.Q, inst.beta[i], fill, float(inst.mandatory[i]), load, vis, 0, 0], np.float32)

def feasible_with_stop(env, inst):
    return env.feasible_actions()

class QNet(nn.Module):

    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(FEAT, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(s, x):
        return s.net(x).squeeze(-1)

def step_reward(env, inst, before):
    P = inst.P
    dc = (env.cost - before[0]) / 100000.0
    de = (env.emis - before[1]) / 100.0
    dr = (env.risk - before[2]) / P.RISK_SCALE
    return -(dc + de + dr)

def terminal_reward(env, inst):
    P = inst.P
    post = ~env.visited
    hr = (inst.beta * (inst.W0 + inst.q_tilde) / inst.B)[post].sum()
    mand_post = (post & inst.mandatory).sum()
    return -(P.HR_COEF * hr / P.RISK_SCALE + 50.0 * mand_post)

def run_episode(qnet, P, seed, eps, algo, gamma=0.99, buffer=None, train_cb=None):
    inst = make_grounded(seed, P=P)
    env = RoutingEnv(inst)
    env.reset()
    n = inst.n
    STOP = n + 1
    steps = 0
    total_r = 0
    while True:
        acts = feasible_with_stop(env, inst)
        if not acts:
            if env.load > 0:
                env.step(inst.treat)
                continue
            break
        feats = np.stack([act_feat(env, inst, a) for a in acts])
        with torch.no_grad():
            qs = qnet(torch.tensor(feats)).numpy()
        a = random.choice(acts) if random.random() < eps else acts[int(qs.argmax())]
        fa = act_feat(env, inst, a)
        before = (env.cost, env.emis, env.risk)
        if a == STOP:
            r = terminal_reward(env, inst)
            if buffer is not None:
                buffer.append((fa, r, None, True))
            total_r += r
            break
        env.step(a)
        r = step_reward(env, inst, before)
        done_env = env._done()
        if done_env and env.load == 0:
            r += terminal_reward(env, inst)
        nxt = None
        if not done_env:
            nacts = feasible_with_stop(env, inst)
            if nacts:
                nxt = np.stack([act_feat(env, inst, na) for na in nacts])
        if buffer is not None:
            buffer.append((fa, r, nxt, done_env))
        total_r += r
        steps += 1
        if train_cb:
            train_cb()
        if done_env or steps > 4 * n:
            if env.load > 0:
                env.step(inst.treat)
            break
    env._final_reward()
    return (env, total_r)

def train_rl(algo, P, episodes=2500):
    qnet = QNet()
    tgt = QNet()
    tgt.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), 0.001)
    buf = deque(maxlen=20000)
    gamma = 0.99

    def learn():
        if len(buf) < 256:
            return
        batch = random.sample(buf, 128)
        loss = 0.0
        fas = torch.tensor(np.stack([b[0] for b in batch]))
        q = qnet(fas)
        targets = torch.zeros(len(batch))
        for k, (fa, r, nxt, done) in enumerate(batch):
            if done or nxt is None:
                targets[k] = r
            else:
                with torch.no_grad():
                    if algo == 'dqn':
                        nq = tgt(torch.tensor(nxt)).max()
                    else:
                        nq = qnet(torch.tensor(nxt)).max()
                targets[k] = r + gamma * float(nq)
        loss = ((q - targets) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (episodes * 0.7))
        run_episode(qnet, P, np.random.randint(1000000), eps, algo, gamma, buf, learn if algo == 'dqn' else None)
        if algo == 'sarsa':
            learn()
        if algo == 'dqn' and ep % 25 == 0:
            tgt.load_state_dict(qnet.state_dict())
    return qnet

def evaluate(qnet, P, seeds):
    objs, served = ([], [])
    for s in seeds:
        env, _ = run_episode(qnet, P, s, eps=0.0, algo='dqn')
        objs.append(env.obj)
        served.append(int(env.visited.sum()))
    return (np.array(objs), np.array(served))
if __name__ == '__main__':
    sys.stdout = open(os.path.join(RES, 'rl_baselines_run.log'), 'w')
    t0 = time.time()
    out = []
    TEST = list(range(20000, 20020))
    for hr in [500, 3000]:
        P = Params(HR_COEF=hr)
        for algo in ['sarsa', 'dqn']:
            print(f'training {algo.upper()} HR={hr} ...')
            qnet = train_rl(algo, P, episodes=2500)
            o, sv = evaluate(qnet, P, TEST)
            out.append(dict(HR_COEF=hr, method=algo.upper(), obj=float(o.mean()), obj_std=float(o.std()), served=float(sv.mean())))
            print(f'  {algo.upper()} HR{hr}: obj={o.mean():.3f}±{o.std():.3f} served={sv.mean():.1f}')
        gobjs = np.array([greedy_solver(make_grounded(s, P=P)).obj for s in TEST])
        out.append(dict(HR_COEF=hr, method='greedy', obj=float(gobjs.mean()), obj_std=float(gobjs.std()), served=49.0))
    import pandas as pd
    pd.DataFrame(out).to_csv(os.path.join(RES, 'rl_baselines.csv'), index=False)
    print('\n=== SARSA/DQN baselines ===')
    print(pd.DataFrame(out).round(3).to_string(index=False))
    print(f'\nDONE ({(time.time() - t0) / 60:.1f} min)')
