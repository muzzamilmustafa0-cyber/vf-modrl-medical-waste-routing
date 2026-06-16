import numpy as np
from routing_env import Params, make_instance, RoutingEnv, greedy_solver

def decode_eval(inst, order):
    P = inst.P
    env = RoutingEnv(inst)
    env.reset()
    for h in order:
        i = h - 1
        if env.load + inst.q_tilde[i] > P.Q:
            env.step(inst.treat)
        if env.veh >= P.n_veh:
            break
        env.step(h)
    if env.load > 0:
        env.step(inst.treat)
    env._final_reward()
    return (np.array([env.cost_n, env.risk_n, env.emis_n]), env.obj, getattr(env, 'infeasible', False))

def make_genome(inst, rng):
    n = inst.n
    perm = rng.permutation(n) + 1
    bits = rng.random(n) < 0.6
    bits[inst.mandatory] = True
    return [perm, bits]

def served_order(inst, genome):
    perm, bits = genome
    return [h for h in perm if bits[h - 1]]

def evaluate(inst, genome):
    f, obj, infeas = decode_eval(inst, served_order(inst, genome))
    if infeas:
        f = f + 1000.0
    return (f, obj)

def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)

def fast_nondom_sort(F):
    n = len(F)
    S = [[] for _ in range(n)]
    nd = np.zeros(n, int)
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                nd[p] += 1
        if nd[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                nd[q] -= 1
                if nd[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]

def crowding(F, front):
    l = len(front)
    if l == 0:
        return {}
    d = {i: 0.0 for i in front}
    F = np.array([F[i] for i in front])
    for m in range(F.shape[1]):
        idx = np.argsort(F[:, m])
        rng = F[idx[-1], m] - F[idx[0], m] + 1e-09
        d[front[idx[0]]] = d[front[idx[-1]]] = 1000000000.0
        for k in range(1, l - 1):
            d[front[idx[k]]] += (F[idx[k + 1], m] - F[idx[k - 1], m]) / rng
    return d

def ox(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.choice(n, 2, replace=False))
    child = -np.ones(n, int)
    child[a:b] = p1[a:b]
    fill = [x for x in p2 if x not in p1[a:b]]
    j = 0
    for i in list(range(b, n)) + list(range(0, a)):
        child[i] = fill[j]
        j += 1
    return child

def crossover(g1, g2, inst, rng):
    perm = ox(g1[0], g2[0], rng)
    mask = rng.random() < 0.5
    bits = (g1[1] if mask else g2[1]).copy()
    bits[inst.mandatory] = True
    return [perm, bits]

def mutate(g, inst, rng, pm=0.2):
    perm, bits = (g[0].copy(), g[1].copy())
    if rng.random() < pm:
        i, j = rng.choice(len(perm), 2, replace=False)
        perm[i], perm[j] = (perm[j], perm[i])
    flip = rng.random(len(bits)) < 0.05
    bits = np.logical_xor(bits, flip)
    bits[inst.mandatory] = True
    return [perm, bits]

def nsga2(inst, pop=80, gens=120, seed=0):
    rng = np.random.default_rng(seed)
    pop_g = [make_genome(inst, rng) for _ in range(pop)]
    F = np.array([evaluate(inst, g)[0] for g in pop_g])
    for _ in range(gens):
        kids = []
        while len(kids) < pop:
            a, b = rng.choice(pop, 2, replace=False)
            c = crossover(pop_g[a], pop_g[b], inst, rng)
            c = mutate(c, inst, rng)
            kids.append(c)
        allg = pop_g + kids
        Fall = np.vstack([F, np.array([evaluate(inst, g)[0] for g in kids])])
        fronts = fast_nondom_sort(Fall)
        newp, newF = ([], [])
        for fr in fronts:
            if len(newp) + len(fr) <= pop:
                for i in fr:
                    newp.append(allg[i])
                    newF.append(Fall[i])
            else:
                cd = crowding(Fall, fr)
                for i in sorted(fr, key=lambda x: -cd[x])[:pop - len(newp)]:
                    newp.append(allg[i])
                    newF.append(Fall[i])
                break
        pop_g, F = (newp, np.array(newF))
    fronts = fast_nondom_sort(F)
    pf = [F[i] for i in fronts[0]]
    objs = [evaluate(inst, g)[1] for g in pop_g]
    best = int(np.argmin(objs))
    return {'pareto': np.array(pf), 'best_obj': float(objs[best]), 'best_genome': pop_g[best], 'best_served': int(served_order(inst, pop_g[best]).__len__())}
if __name__ == '__main__':
    P = Params()
    objs_n, objs_g, served = ([], [], [])
    for s in range(10):
        inst = make_instance(10000 + s, P=P)
        r = nsga2(inst, pop=60, gens=80, seed=s)
        objs_n.append(r['best_obj'])
        served.append(r['best_served'])
        objs_g.append(greedy_solver(inst).obj)
    print(f'NSGA-II : obj {np.mean(objs_n):.2f}±{np.std(objs_n):.2f} | served {np.mean(served):.1f}/{P.n_hosp}')
    print(f'greedy  : obj {np.mean(objs_g):.2f}±{np.std(objs_g):.2f}')
