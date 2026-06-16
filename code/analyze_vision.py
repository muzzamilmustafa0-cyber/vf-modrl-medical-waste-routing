import os, json, glob, argparse, itertools
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'vision', 'runs'))
SEVERITY = {'sharps': 1.0, 'infectious': 0.8, 'pathological': 0.8, 'general': 0.1}

def ece(probs, labels, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0:
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)

def reliability_plot(probs, labels, title, path, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys = ([], [])
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.plot(xs, ys, 'o-')
    ax.set_xlabel('confidence')
    ax.set_ylabel('accuracy')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def latest_run(task):
    cands = sorted(glob.glob(os.path.join(RES, f'*_{task}')))
    return cands[-1] if cands else None

def analyze_cv(run):
    classes = json.load(open(os.path.join(run, 'classes.json')))['classes']
    y = np.load(os.path.join(run, 'test_labels.npy'))
    summary = json.load(open(os.path.join(run, 'all_metrics.json')))
    models = [r['model'] for r in summary]
    cvf1 = {r['model']: r['cv_macroF1_mean'] for r in summary}
    probs = {m: np.load(os.path.join(run, f'{m}_test_probs_ensemble.npy')) for m in models}
    out = os.path.join(run, 'analysis')
    os.makedirs(out, exist_ok=True)
    rows = []
    for m in models:
        p = probs[m]
        pred = p.argmax(1)
        rows.append({'model': m, 'test_acc': accuracy_score(y, pred), 'test_macroF1': f1_score(y, pred, average='macro'), 'ECE': ece(p, y)})
        reliability_plot(p, y, f'{m}', os.path.join(out, f'reliability_{m}.png'))
    w = np.array([cvf1[m] for m in models])
    w = w / w.sum()
    chae = sum((w[i] * probs[m] for i, m in enumerate(models)))
    pred = chae.argmax(1)
    entropy = -(chae * np.log(chae + 1e-09)).sum(1)
    rows.append({'model': 'CHAE', 'test_acc': accuracy_score(y, pred), 'test_macroF1': f1_score(y, pred, average='macro'), 'ECE': ece(chae, y)})
    reliability_plot(chae, y, 'CHAE', os.path.join(out, 'reliability_CHAE.png'))
    np.save(os.path.join(out, 'CHAE_probs.npy'), chae)
    np.save(os.path.join(out, 'CHAE_entropy.npy'), entropy)
    if set(classes) == set(SEVERITY):
        sev = np.array([SEVERITY[c] for c in classes])
        exp_sev = chae @ sev
        var_pen = (chae * (sev[None, :] - exp_sev[:, None]) ** 2).sum(1)
        beta = exp_sev + 0.5 * np.sqrt(var_pen)
        np.save(os.path.join(out, 'beta_per_sample.npy'), beta)
        json.dump({'severity': SEVERITY, 'beta_mean': float(beta.mean()), 'beta_min': float(beta.min()), 'beta_max': float(beta.max())}, open(os.path.join(out, 'beta_summary.json'), 'w'), indent=2)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'model_calibration.csv'), index=False)
    names = models + ['CHAE']
    preds = {m: probs[m].argmax(1) for m in models}
    preds['CHAE'] = chae.argmax(1)
    mat = pd.DataFrame(index=names, columns=names, dtype=float)
    for a, b in itertools.combinations(names, 2):
        ca, cb = (preds[a] == y, preds[b] == y)
        n01 = int((~ca & cb).sum())
        n10 = int((ca & ~cb).sum())
        tb = [[0, n01], [n10, 0]]
        p = mcnemar(tb, exact=n01 + n10 < 25).pvalue
        mat.loc[a, b] = p
        mat.loc[b, a] = p
    mat.to_csv(os.path.join(out, 'mcnemar_pvalues.csv'))
    print(f'\n=== {os.path.basename(run)} ===')
    print(df.round(4).to_string(index=False))
    print('analysis saved ->', out)
    return df

def analyze_xsource(run):
    out = os.path.join(run, 'analysis')
    os.makedirs(out, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(run, '*_holdout_*_metrics.json'))):
        r = json.load(open(f))
        rows.append({'model': r['model'], 'holdout': r['holdout'], 'test_acc': r['test_acc'], 'test_macroF1': r['test_macroF1'], 'kappa': r['test_kappa']})
    df = pd.DataFrame(rows).sort_values(['holdout', 'test_macroF1'], ascending=[True, False])
    df.to_csv(os.path.join(out, 'xsource_summary.csv'), index=False)
    print(f'\n=== {os.path.basename(run)} (cross-source) ===')
    print(df.round(4).to_string(index=False))
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    args = ap.parse_args()
    if args.run:
        runs = [args.run]
    else:
        runs = [r for r in (latest_run('hazard'), latest_run('fine'), latest_run('xsource')) if r]
    for r in runs:
        if os.path.exists(os.path.join(r, 'classes.json')):
            analyze_cv(r)
        elif glob.glob(os.path.join(r, '*_holdout_*_metrics.json')):
            analyze_xsource(r)
        else:
            print('skip (incomplete):', r)
if __name__ == '__main__':
    main()
