import os, glob, json, shutil
import numpy as np
from scipy.optimize import minimize_scalar
VR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'vision', 'runs'))
MODELS = ['vgg16', 'resnet50', 'densenet121', 'efficientnet_b0', 'mobilenet_v3_large', 'convnext_tiny', 'vit_b_16']

def ece(probs, labels, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    corr = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)

def temp_scale(probs, labels):
    logit = np.log(np.clip(probs, 1e-09, 1))
    n = len(labels)
    idx = np.arange(n)
    rng = np.random.default_rng(0)
    rng.shuffle(idx)
    fit, ev = (idx[:n // 2], idx[n // 2:])

    def nll(T):
        z = logit[fit] / T
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        return -np.log(p[np.arange(len(fit)), labels[fit]] + 1e-09).mean()
    T = minimize_scalar(nll, bounds=(0.2, 5.0), method='bounded').x

    def apply(p, T):
        z = np.log(np.clip(p, 1e-09, 1)) / T
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)
    pre = ece(probs[ev], labels[ev])
    post = ece(apply(probs, T)[ev], labels[ev])
    return (float(T), pre, post)

def main():
    dirs = sorted(glob.glob(os.path.join(VR, '*fine_embed*')))
    dirs = [d for d in dirs if 'MERGED' not in d]
    print('source dirs:', [os.path.basename(d) for d in dirs])
    merged = os.path.join(VR, 'fine_embed_MERGED')
    os.makedirs(merged, exist_ok=True)
    for fn in ['classes.json', 'test_labels.npy']:
        for d in dirs:
            if os.path.exists(os.path.join(d, fn)):
                shutil.copy(os.path.join(d, fn), os.path.join(merged, fn))
                break
    summary = []
    for m in MODELS:
        for d in dirs:
            pf = os.path.join(d, f'{m}_test_probs_ensemble.npy')
            mf = os.path.join(d, f'{m}_metrics.json')
            if os.path.exists(pf) and os.path.exists(mf):
                shutil.copy(pf, os.path.join(merged, f'{m}_test_probs_ensemble.npy'))
                shutil.copy(mf, os.path.join(merged, f'{m}_metrics.json'))
                summary.append(json.load(open(mf)))
                break
    json.dump(summary, open(os.path.join(merged, 'all_metrics.json'), 'w'), indent=2)
    print(f'merged {len(summary)}/7 models -> {merged}')
    import analyze_vision
    analyze_vision.analyze_cv(merged)
    chae = np.load(os.path.join(merged, 'analysis', 'CHAE_probs.npy'))
    y = np.load(os.path.join(merged, 'test_labels.npy'))
    T, pre, post = temp_scale(chae, y)
    json.dump({'temperature': T, 'ECE_before': pre, 'ECE_after': post}, open(os.path.join(merged, 'temperature.json'), 'w'), indent=2)
    print(f'CHAE temperature scaling: T={T:.3f}  ECE {pre:.4f} -> {post:.4f}')
if __name__ == '__main__':
    main()
