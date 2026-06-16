import os, glob, numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
import torchvision.transforms as T
from torchvision import models as M
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
UNI = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'unified'))
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'vision', 'gradcam'))
CK = os.path.expanduser('~/medwaste_ckpts')
CLASSES = ['sharps', 'infectious', 'pathological', 'general']
os.makedirs(OUT, exist_ok=True)
tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def load_model():
    ckdir = sorted(glob.glob(os.path.join(CK, '*hazard_embed*')))
    cand = None
    if ckdir:
        cand = sorted(glob.glob(os.path.join(ckdir[-1], 'resnet50_fold*.pt')))
    if not cand:
        cand = sorted(glob.glob(os.path.join(CK, '*hazard*', 'resnet50_fold*.pt')))
    m = M.resnet50()
    m.fc = nn.Linear(m.fc.in_features, 4)
    if cand:
        m.load_state_dict(torch.load(cand[0], map_location='cpu'))
        print('loaded', cand[0])
    else:
        print('WARN: no hazard resnet50 checkpoint; using ImageNet weights head-only')
    m.eval()
    return m

def gradcam(model, x):
    acts, grads = ({}, {})
    h1 = model.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__('a', o.detach()))
    h2 = model.layer4.register_full_backward_hook(lambda m, gi, go: grads.__setitem__('g', go[0].detach()))
    out = model(x)
    c = out.argmax(1)
    model.zero_grad()
    out[0, c].backward()
    a, g = (acts['a'][0], grads['g'][0])
    w = g.mean((1, 2))
    cam = torch.relu((w[:, None, None] * a).sum(0)).numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-09)
    h1.remove()
    h2.remove()
    return (cam, int(c))

def main():
    model = load_model()
    sp = pd.read_csv(os.path.join(UNI, 'splits_embed.csv'))
    test = sp[sp.split == 'test']
    for cls in CLASSES:
        sub = test[test.unified_class == cls].head(3)
        for i, (_, r) in enumerate(sub.iterrows()):
            img = Image.open(os.path.join(UNI, r['path'])).convert('RGB')
            x = tf(img).unsqueeze(0)
            x.requires_grad_(True)
            cam, pred = gradcam(model, x)
            import torch.nn.functional as F
            cam_t = F.interpolate(torch.tensor(cam)[None, None], size=(224, 224), mode='bilinear')[0, 0].numpy()
            base = np.asarray(img.resize((224, 224))) / 255.0
            fig, ax = plt.subplots(1, 2, figsize=(6, 3))
            ax[0].imshow(base)
            ax[0].set_title(f'{cls}')
            ax[0].axis('off')
            ax[1].imshow(base)
            ax[1].imshow(cam_t, cmap='jet', alpha=0.5)
            ax[1].set_title(f'Grad-CAM (pred={CLASSES[pred]})')
            ax[1].axis('off')
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, f'{cls}_{i}.png'), dpi=120)
            plt.close(fig)
    print('Grad-CAM overlays saved ->', OUT)
if __name__ == '__main__':
    main()
