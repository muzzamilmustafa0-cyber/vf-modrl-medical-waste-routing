import pulp, numpy as np
from routing_env import Params, greedy_solver
from grounded_instances import make_grounded

def solve_milp(inst, time_limit=60, msg=False):
    P = inst.P
    n = inst.n
    T = n + 1
    H = list(range(1, n + 1))
    d = inst.d
    tau = inst.tau
    q = inst.q_tilde
    W0 = inst.W0
    B = inst.B
    beta = inst.beta
    arcs = [(0, h) for h in H] + [(i, j) for i in H for j in H if i != j] + [(h, T) for h in H]
    m = pulp.LpProblem('selective_routing', pulp.LpMinimize)
    x = {a: pulp.LpVariable(f'x_{a[0]}_{a[1]}', cat='Binary') for a in arcs}
    f = {a: pulp.LpVariable(f'f_{a[0]}_{a[1]}', lowBound=0) for a in arcs}
    xT0 = pulp.LpVariable('x_T_0', lowBound=0, upBound=P.n_veh, cat='Integer')
    y = {h: pulp.lpSum((x[a] for a in arcs if a[1] == h)) for h in H}
    for h in H:
        m += y[h] <= 1
        m += pulp.lpSum((x[a] for a in arcs if a[1] == h)) == pulp.lpSum((x[a] for a in arcs if a[0] == h))
        if inst.mandatory[h - 1]:
            m += y[h] == 1
    m += pulp.lpSum((x[0, h] for h in H)) == xT0
    m += pulp.lpSum((x[h, T] for h in H)) == xT0
    for h in H:
        m += f[0, h] == 0
        inflow = pulp.lpSum((f[a] for a in arcs if a[1] == h))
        outflow = pulp.lpSum((f[a] for a in arcs if a[0] == h))
        m += inflow + q[h - 1] * y[h] == outflow
    for a in arcs:
        m += f[a] <= P.Q * x[a]
    cost = P.c_km * (pulp.lpSum((d[a] * x[a] for a in arcs)) + d[T, 0] * xT0) + P.theta * pulp.lpSum((q[h - 1] * y[h] for h in H)) + P.C_fixed * xT0
    emis = P.eta0 * (pulp.lpSum((d[a] * x[a] for a in arcs)) + d[T, 0] * xT0) + P.eta1 * pulp.lpSum((d[a] * f[a] for a in arcs))
    trisk = P.rho * pulp.lpSum((tau[a] * f[a] for a in arcs))
    hrisk = P.HR_COEF * pulp.lpSum((beta[h - 1] * (W0[h - 1] + q[h - 1]) / B[h - 1] * (1 - y[h]) for h in H))
    w = P.w
    m += w[0] * cost / 100000.0 + w[1] * (trisk + hrisk) / P.RISK_SCALE + w[2] * emis / 100.0
    m.solve(pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit))
    served = int(sum((round(pulp.value(y[h])) for h in H)))
    return {'obj': pulp.value(m.objective), 'served': served, 'status': pulp.LpStatus[m.status], 'veh': int(round(pulp.value(xT0)))}
if __name__ == '__main__':
    for hr in [500, 3000]:
        P = Params(HR_COEF=hr, n_hosp=7, n_veh=3)
        objs_m, objs_g, gaps = ([], [], [])
        for s in range(5):
            inst = make_grounded(40000 + s, P=P)
            r = solve_milp(inst, time_limit=60)
            g = greedy_solver(inst).obj
            objs_m.append(r['obj'])
            objs_g.append(g)
            print(f"  HR{hr} inst{s}: MILP obj={r['obj']:.3f} ({r['status']}, veh={r['veh']}, served={r['served']}/{P.n_hosp}) | greedy={g:.3f}")
        print(f'HR{hr}: MILP {np.mean(objs_m):.3f} vs greedy {np.mean(objs_g):.3f}  (MILP<=greedy: {all((m <= gg + 1e-06 for m, gg in zip(objs_m, objs_g)))})\n')
