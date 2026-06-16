import os, json, time, argparse, copy, sys, platform, datetime, random
import numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
from torchvision import models as M
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix, cohen_kappa_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
UNI = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'unified'))
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'vision'))
os.makedirs(RES, exist_ok=True)
HAZARD = ['sharps', 'infectious', 'pathological', 'general']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IMG = 224
FINE_MAP = {('mw40', 'gauze'): 'gauze', ('mw40', 'glove_pair_latex'): 'glove', ('mw40', 'glove_pair_nitrile'): 'glove', ('mw40', 'glove_pair_surgery'): 'glove', ('mw40', 'glove_single_latex'): 'glove', ('mw40', 'glove_single_nitrile'): 'glove', ('mw40', 'glove_single_surgery'): 'glove', ('mw40', 'medical_cap'): 'medical_cap', ('mw40', 'medical_glasses'): 'medical_glasses', ('mw40', 'shoe_cover_pair'): 'shoe_cover', ('mw40', 'shoe_cover_single'): 'shoe_cover', ('mw40', 'test_tube'): 'test_tube', ('mw40', 'urine_bag'): 'urine_bag', ('pbw', '(BT) Body Tissue or Organ'): 'body_tissue', ('pbw', '(ME) Metal equipment -packaging'): 'metal_packaging', ('pbw', '(OW) Organic wastes'): 'organic_waste', ('pbw', '(PP) Paper equipment-packaging'): 'paper_packaging', ('pbw', '(SN) Syringe needles'): 'syringe_needle', ('pbw', 'Gauze'): 'gauze', ('pbw', 'Gloves'): 'glove', ('pbw', 'Mask'): 'mask', ('pbw', 'Syringe'): 'syringe', ('pbw', 'Tweezers'): 'tweezers'}

def fine_label(source, orig):
    if source == 'garbage':
        return 'general_waste'
    return FINE_MAP[source, orig]

class Tee:

    def __init__(self, path):
        self.f = open(path, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.stdout.flush()
        self.f.flush()

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class WasteDS(Dataset):

    def __init__(self, df, train):
        self.paths = [os.path.join(UNI, p) for p in df['path']]
        self.y = df['y'].tolist()
        if train:
            self.tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2, 0.05), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        else:
            self.tf = T.Compose([T.Resize(256), T.CenterCrop(IMG), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return (self.tf(Image.open(self.paths[i]).convert('RGB')), self.y[i])

def loader(df, train, bs):
    return DataLoader(WasteDS(df, train), bs, shuffle=train, num_workers=4, pin_memory=True, drop_last=train)

def build(name, nc):
    if name == 'vgg16':
        m = M.vgg16(weights=M.VGG16_Weights.IMAGENET1K_V1)
        m.classifier[6] = nn.Linear(4096, nc)
    elif name == 'resnet50':
        m = M.resnet50(weights=M.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, nc)
    elif name == 'densenet121':
        m = M.densenet121(weights=M.DenseNet121_Weights.IMAGENET1K_V1)
        m.classifier = nn.Linear(m.classifier.in_features, nc)
    elif name == 'efficientnet_b0':
        m = M.efficientnet_b0(weights=M.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, nc)
    elif name == 'mobilenet_v3_large':
        m = M.mobilenet_v3_large(weights=M.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, nc)
    elif name == 'convnext_tiny':
        m = M.convnext_tiny(weights=M.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, nc)
    elif name == 'vit_b_16':
        m = M.vit_b_16(weights=M.ViT_B_16_Weights.IMAGENET1K_V1)
        m.heads.head = nn.Linear(m.heads.head.in_features, nc)
    else:
        raise ValueError(name)
    return m.to(DEVICE)

def run_epoch(model, ld, crit, opt, scaler):
    model.train()
    tot = correct = 0
    loss_sum = 0.0
    for x, y in ld:
        x, y = (x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True))
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            out = model(x)
            loss = crit(out, y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        loss_sum += loss.item() * x.size(0)
        tot += x.size(0)
        correct += (out.argmax(1) == y).sum().item()
    return (loss_sum / tot, correct / tot)

@torch.no_grad()
def predict(model, ld):
    model.eval()
    probs, ys = ([], [])
    for x, y in ld:
        with torch.autocast('cuda', enabled=DEVICE == 'cuda'):
            p = torch.softmax(model(x.to(DEVICE)), 1)
        probs.append(p.float().cpu().numpy())
        ys.append(y.numpy())
    return (np.concatenate(probs), np.concatenate(ys))

def class_weights(df, nc):
    n = df['y'].value_counts()
    w = np.array([len(df) / (nc * n.get(i, 1)) for i in range(nc)], dtype=np.float32)
    return torch.tensor(w, device=DEVICE)

def train_model(name, tr, va, nc, epochs, bs, patience):
    crit = nn.CrossEntropyLoss(weight=class_weights(tr, nc), label_smoothing=0.05)
    model = build(name, nc)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE == 'cuda')
    tl, vl = (loader(tr, True, bs), loader(va, False, bs))
    best_f1, best_state, bad, hist = (-1, None, 0, [])
    for ep in range(epochs):
        tr_loss, tr_acc = run_epoch(model, tl, crit, opt, scaler)
        sched.step()
        vp, vy = predict(model, vl)
        v_acc = accuracy_score(vy, vp.argmax(1))
        f1 = f1_score(vy, vp.argmax(1), average='macro')
        hist.append({'epoch': ep, 'train_loss': round(tr_loss, 5), 'train_acc': round(tr_acc, 5), 'val_acc': round(v_acc, 5), 'val_macroF1': round(f1, 5), 'lr': opt.param_groups[0]['lr']})
        print(f'      ep{ep:02d} train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} val_acc={v_acc:.4f} val_macroF1={f1:.4f}')
        if f1 > best_f1:
            best_f1, best_state, bad = (f1, copy.deepcopy(model.state_dict()), 0)
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return (model, best_f1, hist)

def plot_confusion(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(0.6 * len(classes) + 2, 0.6 * len(classes) + 1.5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    if len(classes) <= 6:
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=7)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_curves(hist_df, name, path):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    for fold, g in hist_df.groupby('fold'):
        ax[0].plot(g['epoch'], g['train_loss'], label=f'f{fold}')
        ax[1].plot(g['epoch'], g['val_macroF1'], label=f'f{fold}')
    ax[0].set_title(f'{name} train loss')
    ax[0].set_xlabel('epoch')
    ax[0].legend(fontsize=7)
    ax[1].set_title(f'{name} val macro-F1')
    ax[1].set_xlabel('epoch')
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def base_frame(splits_file='splits.csv'):
    man = pd.read_csv(os.path.join(UNI, 'manifest.csv'))
    sp = pd.read_csv(os.path.join(UNI, splits_file))[['path', 'split']]
    df = man.merge(sp, on='path', how='inner')
    df['fine'] = [fine_label(s, o) for s, o in zip(df['source'], df['orig_label'])]
    return df

def metrics_record(name, fold_f1, ty, tp, classes, minutes):
    pred = tp.argmax(1)
    nc = len(classes)
    P, R, F, sup = precision_recall_fscore_support(ty, pred, labels=range(nc), zero_division=0)
    cm = confusion_matrix(ty, pred, labels=range(nc))
    return ({'model': name, 'cv_macroF1_mean': float(np.mean(fold_f1)) if fold_f1 else None, 'cv_macroF1_std': float(np.std(fold_f1)) if fold_f1 else None, 'cv_fold_macroF1': [float(x) for x in fold_f1], 'test_acc': float(accuracy_score(ty, pred)), 'test_macroF1': float(f1_score(ty, pred, average='macro')), 'test_kappa': float(cohen_kappa_score(ty, pred)), 'per_class': {classes[i]: {'P': float(P[i]), 'R': float(R[i]), 'F1': float(F[i]), 'support': int(sup[i])} for i in range(nc)}, 'confusion_matrix': cm.tolist(), 'minutes': round(minutes, 1)}, cm)

def run_cv(task, df, label_col, args, run, ckpt_dir, plot_dir):
    classes = sorted(df[label_col].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    df = df.copy()
    df['y'] = df[label_col].map(c2i)
    test_df = df[df.split == 'test']
    summary, all_hist = ([], [])
    for name in args.models:
        t0 = time.time()
        fold_f1 = []
        tp_acc = None
        ty = None
        for fold in range(args.folds):
            va = df[df.split == f'fold{fold}']
            tr = df[(df.split != f'fold{fold}') & (df.split != 'test')]
            print(f'  [{task}/{name}] fold{fold} train={len(tr)} val={len(va)}')
            model, f1, hist = train_model(name, tr, va, len(classes), args.epochs, args.batch, args.patience)
            fold_f1.append(f1)
            for h in hist:
                h.update({'model': name, 'fold': fold})
                all_hist.append(h)
            tp, ty = predict(model, loader(test_df, False, args.batch))
            tp_acc = tp if tp_acc is None else tp_acc + tp
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f'{name}_fold{fold}.pt'))
            np.save(os.path.join(run, f'{name}_fold{fold}_test_probs.npy'), tp)
            print(f'  [{task}/{name}] fold{fold} best val_macroF1={f1:.4f}')
        tp = tp_acc / args.folds
        rec, cm = metrics_record(name, fold_f1, ty, tp, classes, (time.time() - t0) / 60)
        summary.append(rec)
        np.save(os.path.join(run, f'{name}_test_probs_ensemble.npy'), tp)
        json.dump(rec, open(os.path.join(run, f'{name}_metrics.json'), 'w'), indent=2)
        plot_confusion(cm, classes, f'{name} {task} (test ens.)', os.path.join(plot_dir, f'{name}_confusion.png'))
        plot_curves(pd.DataFrame([h for h in all_hist if h['model'] == name]), name, os.path.join(plot_dir, f'{name}_curves.png'))
        print(f"==> {name}: CV macroF1 {rec['cv_macroF1_mean']:.4f}+/-{rec['cv_macroF1_std']:.4f} | TEST acc {rec['test_acc']:.4f} macroF1 {rec['test_macroF1']:.4f} kappa {rec['test_kappa']:.4f} ({rec['minutes']}m)")
    np.save(os.path.join(run, 'test_labels.npy'), ty)
    pd.DataFrame(all_hist).to_csv(os.path.join(run, 'training_history.csv'), index=False)
    json.dump({'classes': classes}, open(os.path.join(run, 'classes.json'), 'w'), indent=2)
    return summary

def run_xsource(df, args, run, ckpt_dir, plot_dir):
    summary, all_hist = ([], [])
    for holdout in ['mw40', 'pbw']:
        train_src = [s for s in ['mw40', 'pbw', 'garbage'] if s != holdout]
        tr_all = df[df.source.isin(train_src)]
        te_all = df[df.source == holdout]
        shared = sorted(set(tr_all['unified_class']) & set(te_all['unified_class']))
        classes = shared
        c2i = {c: i for i, c in enumerate(classes)}
        tr = tr_all[tr_all.unified_class.isin(shared)].copy()
        tr['y'] = tr['unified_class'].map(c2i)
        te = te_all[te_all.unified_class.isin(shared)].copy()
        te['y'] = te['unified_class'].map(c2i)
        va = tr.groupby('y', group_keys=False).apply(lambda d: d.sample(frac=0.12, random_state=args.seed))
        trn = tr.drop(va.index)
        print(f'\n## xsource holdout={holdout} | classes={classes} | train={len(trn)} val={len(va)} test={len(te)}')
        for name in args.models:
            t0 = time.time()
            model, f1, hist = train_model(name, trn, va, len(classes), args.epochs, args.batch, args.patience)
            for h in hist:
                h.update({'model': name, 'holdout': holdout})
                all_hist.append(h)
            tp, ty = predict(model, loader(te, False, args.batch))
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f'{name}_holdout_{holdout}.pt'))
            np.save(os.path.join(run, f'{name}_holdout_{holdout}_probs.npy'), tp)
            rec, cm = metrics_record(name, [], ty, tp, classes, (time.time() - t0) / 60)
            rec['holdout'] = holdout
            rec['classes'] = classes
            summary.append(rec)
            json.dump(rec, open(os.path.join(run, f'{name}_holdout_{holdout}_metrics.json'), 'w'), indent=2)
            plot_confusion(cm, classes, f'{name} xsrc->{holdout}', os.path.join(plot_dir, f'{name}_holdout_{holdout}_cm.png'))
            print(f"==> [{name}] holdout {holdout}: TEST acc {rec['test_acc']:.4f} macroF1 {rec['test_macroF1']:.4f} kappa {rec['test_kappa']:.4f} ({rec['minutes']}m)")
    pd.DataFrame(all_hist).to_csv(os.path.join(run, 'training_history.csv'), index=False)
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['hazard', 'fine', 'xsource'], default='hazard')
    ap.add_argument('--models', nargs='+', default=['vgg16', 'resnet50', 'densenet121', 'efficientnet_b0', 'mobilenet_v3_large', 'convnext_tiny', 'vit_b_16'])
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--batch', type=int, default=40)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--splits', default='splits.csv', help='splits.csv (random) or splits_grouped.csv (leak-free)')
    ap.add_argument('--ckpt-root', default=os.path.expanduser('~/medwaste_ckpts'), help='bulky checkpoints go here (keep OFF OneDrive); logs/metrics stay in project')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    set_seed(args.seed)
    suffix = '' if args.splits == 'splits.csv' else '_' + os.path.splitext(args.splits)[0].replace('splits_', '')
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    run = os.path.join(RES, 'runs', f'{stamp}_{args.task}{suffix}')
    ckpt_dir = os.path.join(args.ckpt_root, f'{stamp}_{args.task}')
    plot_dir = os.path.join(run, 'plots')
    for d in (run, ckpt_dir, plot_dir):
        os.makedirs(d, exist_ok=True)
    sys.stdout = Tee(os.path.join(run, 'run.log'))
    df = base_frame(args.splits)
    if args.smoke:
        args.models = args.models[:1]
        args.epochs = 1
        args.folds = 2
        df = df.groupby('unified_class', group_keys=False).apply(lambda d: d.sample(min(60, len(d)), random_state=0))
    env = {'timestamp': stamp, 'task': args.task, 'args': vars(args), 'device': DEVICE, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'python': sys.version.split()[0], 'platform': platform.platform(), 'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__, 'img_size': IMG, 'seed': args.seed, 'n_rows': int(len(df)), 'ckpt_dir': ckpt_dir}
    json.dump(env, open(os.path.join(run, 'config.json'), 'w'), indent=2)
    print('RUN', run)
    print(json.dumps(env, indent=2))
    if args.task == 'hazard':
        summary = run_cv('hazard', df, 'unified_class', args, run, ckpt_dir, plot_dir)
    elif args.task == 'fine':
        summary = run_cv('fine', df, 'fine', args, run, ckpt_dir, plot_dir)
    else:
        summary = run_xsource(df, args, run, ckpt_dir, plot_dir)
    json.dump(summary, open(os.path.join(run, 'all_metrics.json'), 'w'), indent=2)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ('per_class', 'confusion_matrix', 'cv_fold_macroF1', 'classes')} for r in summary]).to_csv(os.path.join(run, 'benchmark_summary.csv'), index=False)
    print('\nAll results + logs saved under:', run)
if __name__ == '__main__':
    main()
