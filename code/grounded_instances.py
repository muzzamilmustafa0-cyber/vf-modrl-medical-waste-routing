import os, numpy as np, pandas as pd
from routing_env import Params, Instance
FC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'forecasting'))
SEVERITY = {'sharps': 1.0, 'infectious': 0.8, 'pathological': 0.8, 'general': 0.1}
FORECAST_MAPE = 0.06

def hospital_profiles():
    df = pd.read_csv(os.path.join(FC, 'waste_timeseries.csv'))
    g = df.groupby('hospital_id')[['waste_kg', 'infectious_kg', 'sharps_kg', 'pathological_kg', 'general_kg']].mean()
    frac = g[['sharps_kg', 'infectious_kg', 'pathological_kg', 'general_kg']].div(g[['sharps_kg', 'infectious_kg', 'pathological_kg', 'general_kg']].sum(1), axis=0)
    beta = SEVERITY['sharps'] * frac['sharps_kg'] + SEVERITY['infectious'] * frac['infectious_kg'] + SEVERITY['pathological'] * frac['pathological_kg'] + SEVERITY['general'] * frac['general_kg']
    return pd.DataFrame({'q_base': g['waste_kg'].values, 'beta': beta.values, 'shar': frac['sharps_kg'].values, 'inf': frac['infectious_kg'].values, 'pat': frac['pathological_kg'].values, 'gen': frac['general_kg'].values}, index=g.index)
_PROF = None

def make_grounded(seed=0, P: Params=None, forecast_mape=FORECAST_MAPE):
    """RoutingEnv Instance with grounded beta_i and forecast q_hat_i (+daily noise)."""
    global _PROF
    if _PROF is None:
        _PROF = hospital_profiles()
    P = P or Params()
    rng = np.random.default_rng(seed)
    prof = _PROF
    n = min(P.n_hosp, len(prof))
    sel = rng.choice(len(prof), n, replace=False)
    q_base = prof['q_base'].values[sel]
    beta = prof['beta'].values[sel]
    coords = np.zeros((n + 2, 2))
    coords[0] = [12.5, 12.5]
    coords[1:n + 1] = rng.uniform(0, 25, (n, 2))
    coords[n + 1] = [24.0, 1.0]
    diff = coords[:, None, :] - coords[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1)) * P.road_factor
    tau = d / P.speed * 60.0
    q_hat = q_base * rng.lognormal(0, 0.12, n)
    eps = forecast_mape * q_hat
    q_tilde = q_hat + P.Lambda * eps
    W0 = q_hat * rng.uniform(0.1, 0.9, n)
    B = (W0 + q_tilde) * rng.uniform(1.5, 3.5, n)
    s0 = rng.uniform(0, 2, n)
    Smax = rng.uniform(2, 4, n)
    HRmax = np.full(n, 1.0)
    fill = (W0 + q_tilde) / B
    next_fill = (W0 + 2 * q_tilde) / B
    hosp_risk = beta * (W0 + q_tilde) / B
    mandatory = (fill >= P.F_crit) | (next_fill > 1.0) | (s0 + 1 > Smax) | (hosp_risk > HRmax)
    P2 = Params(**{**P.__dict__, 'n_hosp': n})
    return Instance(P2, coords, d, tau, q_tilde, W0, B, s0, Smax, beta, HRmax, mandatory)
if __name__ == '__main__':
    prof = hospital_profiles()
    print('grounded beta_i distribution (from real hazard composition):')
    print(f'  mean={prof.beta.mean():.3f}  min={prof.beta.min():.3f}  max={prof.beta.max():.3f}  std={prof.beta.std():.3f}')
    print(f'  (placeholder was uniform[0.3,1.0]; grounded reflects real sharps/infectious mix)')
    print('\nsample hospitals (q_base kg, beta, composition):')
    print(prof.head(5).round(3).to_string())
    from routing_env import greedy_solver
    inst = make_grounded(seed=1)
    print(f'\ngrounded instance: {inst.n} hosp, mandatory={int(inst.mandatory.sum())}, total q_tilde={inst.q_tilde.sum():.0f} kg, beta range [{inst.beta.min():.2f},{inst.beta.max():.2f}]')
    e = greedy_solver(inst)
    print(f'greedy obj={e.obj:.2f} served={int(e.visited.sum())}/{inst.n}')
