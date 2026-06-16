import os, json, time, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch, torch.nn as nn
FC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'forecasting'))
RES = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'forecasting'))
os.makedirs(RES, exist_ok=True)
CPU = torch.device('cpu')
TEST_START = '2023-07-01'
LAGS = [1, 7, 14]
torch.manual_seed(42)
np.random.seed(42)

def mape(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    m = y > 1e-06
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100)

def scores(y, p):
    return {'MAE': float(mean_absolute_error(y, p)), 'RMSE': float(np.sqrt(mean_squared_error(y, p))), 'MAPE': mape(y, p)}

def build_features(df):
    df = df.sort_values(['hospital_id', 'date']).copy()
    g = df.groupby('hospital_id')['waste_kg']
    for L in LAGS:
        df[f'lag{L}'] = g.shift(L)
    df['roll7_mean'] = g.shift(1).rolling(7).mean().reset_index(0, drop=True)
    df['roll7_std'] = g.shift(1).rolling(7).std().reset_index(0, drop=True)
    df['dow_sin'] = np.sin(2 * np.pi * df['dow'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dow'] / 7)
    df['month'] = pd.to_datetime(df['date']).dt.month
    return df.dropna().reset_index(drop=True)
FEATS = [f'lag{L}' for L in LAGS] + ['roll7_mean', 'roll7_std', 'dow_sin', 'dow_cos', 'is_weekend', 'is_holiday', 'month', 'beds', 'patient_inflow']

class SeqNet(nn.Module):

    def __init__(self, kind, nfeat, hid=64):
        super().__init__()
        rnn = nn.LSTM if kind == 'lstm' else nn.GRU
        self.rnn = rnn(nfeat, hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1]).squeeze(-1)

def make_sequences(df, feat_cols, L=14):
    Xs, ys, te = ([], [], [])
    for _, g in df.groupby('hospital_id'):
        g = g.sort_values('date')
        F = g[feat_cols].values.astype(np.float32)
        y = g['waste_kg'].values.astype(np.float32)
        d = g['date'].values
        for k in range(L, len(g)):
            Xs.append(F[k - L:k])
            ys.append(y[k])
            te.append(d[k] >= TEST_START)
    return (np.array(Xs), np.array(ys), np.array(te))

def run_neural(kind, df, log):
    feat_cols = FEATS
    sc = StandardScaler().fit(df[df.date < TEST_START][feat_cols])
    dfx = df.copy()
    dfx[feat_cols] = sc.transform(df[feat_cols])
    X, y, te = make_sequences(dfx, feat_cols)
    Xtr, ytr = (X[~te], y[~te])
    Xte, yte = (X[te], y[te])
    net = SeqNet(kind, X.shape[2]).to(CPU)
    opt = torch.optim.Adam(net.parameters(), 0.001)
    lossf = nn.L1Loss()
    Xtr_t = torch.tensor(Xtr)
    ytr_t = torch.tensor(ytr)
    bs = 512
    for ep in range(15):
        net.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = net(Xtr_t[idx])
            loss = lossf(out, ytr_t[idx])
            loss.backward()
            opt.step()
        print(f'    [{kind}] ep{ep:02d} train L1={loss.item():.2f}')
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(Xte)).numpy()
    return (yte, np.clip(pred, 0, None))

def main():
    sys.stdout = open(os.path.join(RES, 'run.log'), 'w', encoding='utf-8')

    class T:

        def __init__(s, f):
            s.f, s.o = (f, sys.__stdout__)

        def write(s, x):
            s.f.write(x)
            s.o.write(x)
            s.f.flush()

        def flush(s):
            s.f.flush()
            s.o.flush()
    sys.stdout = T(sys.stdout)
    df = pd.read_csv(os.path.join(FC, 'waste_timeseries.csv'))
    df = build_features(df)
    tr = df[df.date < TEST_START]
    teM = df.date >= TEST_START
    print(f'rows={len(df)} train={len(tr)} test={int(teM.sum())} hospitals={df.hospital_id.nunique()}')
    results = {}
    preds = {}
    y = df.loc[teM, 'waste_kg'].values
    p = df.loc[teM, 'lag7'].values
    results['SeasonalNaive'] = scores(y, p)
    preds['SeasonalNaive'] = (y, p)
    from statsmodels.tsa.arima.model import ARIMA
    ay, ap = ([], [])
    for hid, g in df.groupby('hospital_id'):
        g = g.sort_values('date')
        tr_y = g[g.date < TEST_START]['waste_kg'].values
        te_y = g[g.date >= TEST_START]['waste_kg'].values
        try:
            m = ARIMA(tr_y, order=(2, 1, 2)).fit()
            fc = m.forecast(steps=len(te_y))
        except Exception:
            fc = np.repeat(tr_y[-1], len(te_y))
        ay.extend(te_y)
        ap.extend(np.clip(fc, 0, None))
    results['ARIMA'] = scores(ay, ap)
    preds['ARIMA'] = (np.array(ay), np.array(ap))
    sc = StandardScaler().fit(tr[FEATS])
    Xtr, ytr = (sc.transform(tr[FEATS]), tr['waste_kg'].values)
    Xte, yte = (sc.transform(df.loc[teM, FEATS]), df.loc[teM, 'waste_kg'].values)
    for nm, mdl in [('SVR', SVR(C=100, epsilon=1.0)), ('RandomForest', RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42))]:
        t0 = time.time()
        mdl.fit(Xtr, ytr)
        p = np.clip(mdl.predict(Xte), 0, None)
        results[nm] = scores(yte, p)
        preds[nm] = (yte, p)
        print(f'  {nm} done ({time.time() - t0:.0f}s) -> {results[nm]}')
    for kind in ['lstm', 'gru']:
        t0 = time.time()
        yt, p = run_neural(kind, df, None)
        results[kind.upper()] = scores(yt, p)
        preds[kind.upper()] = (yt, p)
        print(f'  {kind.upper()} done ({time.time() - t0:.0f}s) -> {results[kind.upper()]}')
    tab = pd.DataFrame(results).T[['MAE', 'RMSE', 'MAPE']].round(3).sort_values('RMSE')
    tab.to_csv(os.path.join(RES, 'benchmark.csv'))
    json.dump(results, open(os.path.join(RES, 'benchmark.json'), 'w'), indent=2)
    best = tab.index[0]
    yb, pb = preds[best]
    print('\n=== FORECAST BENCHMARK (sorted by RMSE) ===')
    print(tab.to_string())
    print(f'\nbest model: {best}')
    print('saved ->', RES)
if __name__ == '__main__':
    main()
