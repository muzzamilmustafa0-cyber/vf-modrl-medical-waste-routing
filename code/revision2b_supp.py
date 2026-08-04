import os, json, numpy as np, torch
from routing_env import Params
from vf_modrl import VFMODRL, rollout, gen_batch
import grounded_instances as GI
from grounded_instances import make_grounded
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'routing'))
TEST = list(range(50000, 50040))
HR = 3000
pol = VFMODRL()
pol.load_state_dict(torch.load(os.path.join(RES, 'seeds', 'vf_seed0.pt'), map_location='cpu'))
pol.eval()
P = Params(HR_COEF=HR)
configs = {'full': (False, False, True), '-vision': (True, False, True), '-forecast': (False, True, True), '-safety': (False, False, False)}
abl = {}
for name, (bb, naive, safe) in configs.items():
    o, sv, rk, mand = ([], [], [], [])
    for s in TEST:
        T, _ = gen_batch(1, P, seed0=s, maker=make_grounded, blind_beta=bb)
        if naive:
            T['q'] = torch.full_like(T['q'], float(T['q'].mean()))
        with torch.no_grad():
            R, _, info = rollout(pol, T, P, greedy=True, safe=safe)
        o.append(float(-R[0]))
        sv.append(float(info['served'][0]))
        rk.append(float(info['risk'][0]) / P.RISK_SCALE)
        mand.append(float(info['mand_post'][0]))
    abl[name] = {'obj': round(float(np.mean(o)), 3), 'served': round(float(np.mean(sv)), 2), 'risk_norm': round(float(np.mean(rk)), 3), 'feasible_rate': round(float(np.mean([m == 0 for m in mand])), 3), 'max_violations': int(np.max(mand))}
full_r = abl['full']['risk_norm']
nov_r = abl['-vision']['risk_norm']
abl['_vision_risk_reduction_pct'] = round((nov_r - full_r) / nov_r * 100, 1) if nov_r else None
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
    sens.append({'severity': infp, 'obj': round(float(np.mean(o)), 3), 'served': round(float(np.mean(sv)), 1)})
GI.SEVERITY = base
GI._PROF = None
d = json.load(open(os.path.join(RES, 'revision2.json')))
d['ablation_full'] = abl
d['severity_sensitivity_newpolicy'] = sens
json.dump(d, open(os.path.join(RES, 'revision2.json'), 'w'), indent=2)
print('ablation_full:', json.dumps(abl))
print('severity:', json.dumps(sens))
