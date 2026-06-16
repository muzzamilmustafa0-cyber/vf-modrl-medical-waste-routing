import os, csv
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
UNI = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'unified'))
SEED = 42
N_FOLDS = 5
TEST_FRAC = 0.15
df = pd.read_csv(os.path.join(UNI, 'manifest.csv'))
y = df['unified_class'].values
idx_trainval, idx_test = train_test_split(df.index.values, test_size=TEST_FRAC, stratify=y, random_state=SEED)
df['split'] = ''
df.loc[idx_test, 'split'] = 'test'
tv = df.loc[idx_trainval]
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for fold, (_, val_idx) in enumerate(skf.split(tv.index.values, tv['unified_class'].values)):
    real_idx = tv.index.values[val_idx]
    df.loc[real_idx, 'split'] = f'fold{fold}'
out = df[['path', 'unified_class', 'split']]
out.to_csv(os.path.join(UNI, 'splits.csv'), index=False)
print('split distribution (rows = split, cols = class):')
print(pd.crosstab(df['split'], df['unified_class'], margins=True))
assert (df['split'] != '').all(), 'some rows unassigned!'
print('\nsplits.csv written:', os.path.join(UNI, 'splits.csv'))
