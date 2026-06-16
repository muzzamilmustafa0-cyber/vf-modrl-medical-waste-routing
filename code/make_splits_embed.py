import os, numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
from torchvision import models as M
from sklearn.model_selection import StratifiedGroupKFold
UNI = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'unified'))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
THRESH = 0.92
N_SPLITS = 6
SEED = 42

class DS(Dataset):

    def __init__(self, paths):
        self.paths = paths
        self.tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(os.path.join(UNI, self.paths[i])).convert('RGB'))

class UF:

    def __init__(s, n):
        s.p = list(range(n))

    def find(s, x):
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]
            x = s.p[x]
        return x

    def union(s, a, b):
        s.p[s.find(a)] = s.find(b)

@torch.no_grad()
def embed(paths):
    net = M.resnet50(weights=M.ResNet50_Weights.IMAGENET1K_V2)
    net.fc = nn.Identity()
    net.eval().to(DEV)
    dl = DataLoader(DS(paths), 64, shuffle=False, num_workers=4, pin_memory=True)
    out = []
    for x in dl:
        with torch.autocast('cuda', enabled=DEV == 'cuda'):
            f = net(x.to(DEV))
        out.append(torch.nn.functional.normalize(f.float(), dim=1).cpu().numpy())
    return np.concatenate(out)

def main():
    df = pd.read_csv(os.path.join(UNI, 'manifest.csv'))
    paths = df['path'].tolist()
    cls = df['unified_class'].values
    print(f'embedding {len(paths)} images on {DEV} ...')
    E = embed(paths)
    n = len(E)
    uf = UF(n)
    bs = 1024
    pairs = 0
    for s in range(0, n, bs):
        sim = E[s:s + bs] @ E.T
        for r in range(sim.shape[0]):
            i = s + r
            js = np.where((sim[r] > THRESH) & (np.arange(n) > i))[0]
            for j in js:
                if cls[i] == cls[j]:
                    uf.union(i, j)
                    pairs += 1
    groups = np.array([uf.find(i) for i in range(n)])
    _, groups = np.unique(groups, return_inverse=True)
    df['group_id'] = groups
    G = df.group_id.nunique()
    print(f'near-dup pairs={pairs}  groups={G}  (compression {n / G:.2f}x)')
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold = np.empty(n, dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df['unified_class'], groups)):
        fold[idx] = k
    df['split'] = ['test' if f == N_SPLITS - 1 else f'fold{f}' for f in fold]
    df[['path', 'group_id']].to_csv(os.path.join(UNI, 'embed_groups.csv'), index=False)
    df[['path', 'unified_class', 'split']].to_csv(os.path.join(UNI, 'splits_embed.csv'), index=False)
    print('\nsplit x class:\n', pd.crosstab(df.split, df.unified_class, margins=True))
    print('groups spanning >1 split (must be 0):', int((df.groupby('group_id').split.nunique() > 1).sum()))
    print('written: splits_embed.csv')
if __name__ == '__main__':
    main()
