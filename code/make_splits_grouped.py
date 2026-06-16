import os
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
UNI = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'unified'))
SEED = 42
HAM = 5
N_SPLITS = 6

def ahash(path, s=8):
    try:
        a = np.asarray(Image.open(path).convert('L').resize((s, s)), dtype=np.float32)
        return (a > a.mean()).flatten()
    except Exception:
        return None

class UF:

    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)

def main():
    df = pd.read_csv(os.path.join(UNI, 'manifest.csv'))
    H, keep = ([], [])
    for p in df['path']:
        h = ahash(os.path.join(UNI, p))
        if h is not None:
            H.append(h)
            keep.append(p)
    H = np.array(H)
    df = df[df['path'].isin(keep)].reset_index(drop=True)
    n = len(H)
    uf = UF(n)
    cls = df['unified_class'].values
    for i in range(n):
        diff = (H[i] != H).sum(1)
        for j in np.where(diff <= HAM)[0]:
            if j > i and cls[i] == cls[j]:
                uf.union(i, j)
    groups = np.array([uf.find(i) for i in range(n)])
    _, groups = np.unique(groups, return_inverse=True)
    df['group_id'] = groups
    print(f'images={n}  unique near-dup groups={df.group_id.nunique()} (compression {n / df.group_id.nunique():.2f}x)')
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_of = np.empty(n, dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df['unified_class'], groups)):
        fold_of[idx] = k
    df['split'] = ['test' if f == N_SPLITS - 1 else f'fold{f}' for f in fold_of]
    df[['path', 'group_id']].to_csv(os.path.join(UNI, 'dup_groups.csv'), index=False)
    df[['path', 'unified_class', 'split']].to_csv(os.path.join(UNI, 'splits_grouped.csv'), index=False)
    print('\nsplit x class:')
    print(pd.crosstab(df['split'], df['unified_class'], margins=True))
    bad = df.groupby('group_id')['split'].nunique()
    print('\ngroups spanning >1 split (must be 0):', int((bad > 1).sum()))
    print('written: splits_grouped.csv, dup_groups.csv')
if __name__ == '__main__':
    main()
