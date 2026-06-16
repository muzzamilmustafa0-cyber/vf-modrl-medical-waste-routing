import numpy as np
from dataclasses import dataclass, field

@dataclass
class Params:
    n_hosp: int = 49
    n_veh: int = 6
    Q: float = 2000.0
    speed: float = 40.0
    road_factor: float = 1.3
    c_km: float = 60.0
    theta: float = 15.0
    C_fixed: float = 5000.0
    eta0: float = 0.25
    eta1: float = 0.0003
    rho: float = 0.002
    HR_COEF: float = 500.0
    RISK_SCALE: float = 5000.0
    F_crit: float = 0.85
    Lambda: float = 1.0
    w: tuple = (1.0, 1.0, 1.0)

@dataclass
class Instance:
    P: Params
    coords: np.ndarray
    d: np.ndarray
    tau: np.ndarray
    q_tilde: np.ndarray
    W0: np.ndarray
    B: np.ndarray
    s0: np.ndarray
    Smax: np.ndarray
    beta: np.ndarray
    HRmax: np.ndarray
    mandatory: np.ndarray

    @property
    def n(self):
        return self.P.n_hosp

    @property
    def depot(self):
        return 0

    @property
    def treat(self):
        return self.P.n_hosp + 1

def make_instance(seed=0, P: Params=None, q_hat=None, eps=None, beta=None):
    rng = np.random.default_rng(seed)
    P = P or Params()
    n = P.n_hosp
    coords = np.zeros((n + 2, 2))
    coords[0] = [12.5, 12.5]
    coords[1:n + 1] = rng.uniform(0, 25, size=(n, 2))
    coords[n + 1] = [24.0, 1.0]
    diff = coords[:, None, :] - coords[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1)) * P.road_factor
    tau = d / P.speed * 60.0
    if q_hat is None:
        beds = rng.choice([550, 250, 70], size=n, p=[0.06, 0.2, 0.74]).astype(float)
        q_hat = beds * rng.uniform(0.85, 1.05, n)
    if eps is None:
        eps = 0.1 * q_hat
    q_tilde = q_hat + P.Lambda * eps
    W0 = q_hat * rng.uniform(0.1, 0.9, n)
    B = (W0 + q_tilde) * rng.uniform(1.5, 3.5, n)
    s0 = rng.uniform(0, 2, n)
    Smax = rng.uniform(2, 4, n)
    if beta is None:
        beta = rng.uniform(0.3, 1.0, n)
    HRmax = np.full(n, 1.0)
    fill = (W0 + q_tilde) / B
    next_fill = (W0 + 2 * q_tilde) / B
    hosp_risk = beta * (W0 + q_tilde) / B
    mandatory = (fill >= P.F_crit) | (next_fill > 1.0) | (s0 + 1 > Smax) | (hosp_risk > HRmax)
    return Instance(P, coords, d, tau, q_tilde, W0, B, s0, Smax, beta, HRmax, mandatory)

class RoutingEnv:

    def __init__(self, inst: Instance):
        self.I = inst
        self.P = inst.P

    def reset(self):
        n = self.I.n
        self.visited = np.zeros(n, dtype=bool)
        self.veh = 0
        self.cur = self.I.depot
        self.load = 0.0
        self.time = 0.0
        self.used_veh = 0
        self.cost = self.risk = self.emis = 0.0
        self.route = [[self.I.depot]]
        return self._obs()

    def _hosp_feasible(self, j):
        i = j - 1
        if self.visited[i]:
            return False
        if self.load + self.I.q_tilde[i] > self.P.Q:
            return False
        return True

    def feasible_actions(self):
        acts = [j for j in range(1, self.I.n + 1) if self._hosp_feasible(j)]
        if not acts or self.load > 0:
            acts = acts + [self.I.treat]
        return acts

    def step(self, node):
        I, P = (self.I, self.P)
        d = I.d[self.cur, node]
        t = I.tau[self.cur, node]
        self.emis += P.eta0 * d + P.eta1 * self.load * d
        self.cost += P.c_km * d
        self.risk += P.rho * self.load * t
        self.time += t
        self.route[-1].append(node)
        if node == I.treat:
            self.cost += P.theta * self.load
            self.cost += P.C_fixed
            self.used_veh += 1
            self.cost += P.c_km * I.d[I.treat, I.depot]
            self.emis += P.eta0 * I.d[I.treat, I.depot]
            self.load = 0.0
            self.cur = I.depot
            self.veh += 1
            self.route.append([I.depot])
        else:
            i = node - 1
            self.visited[i] = True
            self.load += I.q_tilde[i]
            self.cur = node
        done = self._done()
        rew = None
        if done:
            rew = self._final_reward()
        return (self._obs(), rew, done)

    def _done(self):
        all_mand = self.visited[self.I.mandatory].all() if self.I.mandatory.any() else True
        no_more = self.veh >= self.P.n_veh or len(self.feasible_actions()) == 0
        return all_mand and self.load == 0 and (no_more or self.visited.all()) or self.veh >= self.P.n_veh

    def _postpone_penalty(self):
        I = self.I
        post = ~self.visited
        hr = (I.beta * (I.W0 + I.q_tilde) / I.B)[post].sum()
        mand_post = (post & I.mandatory).sum()
        return (hr, mand_post)

    def _final_reward(self):
        P = self.P
        hr, mand_post = self._postpone_penalty()
        total_risk = self.risk + P.HR_COEF * hr
        self.risk = total_risk
        c = self.cost / 100000.0
        r = total_risk / P.RISK_SCALE
        e = self.emis / 100.0
        w = P.w
        obj = w[0] * c + w[1] * r + w[2] * e
        obj += 50.0 * mand_post
        self.infeasible = mand_post > 0
        self.obj = obj
        self.cost_n = c
        self.risk_n = r
        self.emis_n = e
        return -obj

    def _obs(self):
        I = self.I
        return {'cur': self.cur, 'load': self.load, 'veh': self.veh, 'time': self.time, 'visited': self.visited.copy(), 'feasible': self.feasible_actions()}

def greedy_solver(inst: Instance, seed=0):
    env = RoutingEnv(inst)
    env.reset()
    steps = 0
    while True:
        acts = env.feasible_actions()
        if not acts:
            break
        I = inst
        hosp_acts = [a for a in acts if a != I.treat]
        if hosp_acts:

            def key(a):
                i = a - 1
                return (0 if I.mandatory[i] else 1, I.d[env.cur, a])
            node = min(hosp_acts, key=key)
        else:
            node = I.treat
        _, rew, done = env.step(node)
        steps += 1
        if done or steps > 5000:
            break
    if env.load > 0:
        env.step(inst.treat)
    if not hasattr(env, 'obj'):
        env._final_reward()
    return env

def random_solver(inst: Instance, seed=0):
    rng = np.random.default_rng(seed)
    env = RoutingEnv(inst)
    env.reset()
    steps = 0
    while True:
        acts = env.feasible_actions()
        if not acts:
            break
        node = int(rng.choice(acts))
        _, rew, done = env.step(node)
        steps += 1
        if done or steps > 5000:
            break
    if env.load > 0:
        env.step(inst.treat)
    if not hasattr(env, 'obj'):
        env._final_reward()
    return env
if __name__ == '__main__':
    P = Params()
    inst = make_instance(seed=1, P=P)
    print(f'instance: {inst.n} hospitals, mandatory={int(inst.mandatory.sum())}, total q_tilde={inst.q_tilde.sum():.0f} kg, fleet cap={P.n_veh * P.Q:.0f} kg')
    for name, solver in [('random', random_solver), ('greedy', greedy_solver)]:
        objs = []
        infeas = 0
        served = []
        for s in range(20):
            env = solver(inst, seed=s)
            objs.append(env.obj)
            infeas += int(getattr(env, 'infeasible', False))
            served.append(int(env.visited.sum()))
        print(f'{name:7}: obj {np.mean(objs):.2f}±{np.std(objs):.2f} | served {np.mean(served):.1f}/{inst.n} | infeasible {infeas}/20 | used_veh {env.used_veh}')
