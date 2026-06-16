import os, numpy as np, pandas as pd
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'dataset', 'forecasting'))
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)
N_HOSP = 49
START = '2021-01-01'
DAYS = 3 * 365 + 1
TOTAL_RATE = 2.79 + 1.7 + 0.29 + 0.15 + 0.06
CALIB = 0.25
TYPE_FRACS = {'general_clinic': {'general': 0.72, 'infectious': 0.18, 'sharps': 0.04, 'pathological': 0.03, 'pharma': 0.03}, 'surgical': {'general': 0.35, 'infectious': 0.3, 'sharps': 0.22, 'pathological': 0.08, 'pharma': 0.05}, 'maternity': {'general': 0.45, 'infectious': 0.35, 'sharps': 0.08, 'pathological': 0.1, 'pharma': 0.02}, 'oncology': {'general': 0.4, 'infectious': 0.22, 'sharps': 0.1, 'pathological': 0.12, 'pharma': 0.16}, 'lab': {'general': 0.38, 'infectious': 0.2, 'sharps': 0.25, 'pathological': 0.15, 'pharma': 0.02}}

def make_hospitals():
    rows = []
    sizes = [('large', RNG.integers(450, 700)) for _ in range(3)] + [('medium', RNG.integers(120, 320)) for _ in range(10)] + [('small', RNG.integers(20, 110)) for _ in range(36)]
    RNG.shuffle(sizes)
    htypes = list(TYPE_FRACS)
    for i, (cat, beds) in enumerate(sizes):
        rows.append({'hospital_id': f'H{i + 1:02d}', 'category': cat, 'beds': int(beds), 'htype': htypes[RNG.integers(len(htypes))], 'base_occupancy': float(np.clip(RNG.normal(0.78, 0.08), 0.45, 0.97))})
    return pd.DataFrame(rows)

def covid_factor(dates):
    t = (dates - pd.Timestamp('2021-01-01')).days.values.astype(float)
    g = lambda c, w, a: a * np.exp(-0.5 * ((t - c) / w) ** 2)
    return 1.0 + g(180, 45, 0.55) + g(390, 35, 0.4)

def main():
    hosp = make_hospitals()
    hosp.to_csv(os.path.join(OUT, 'hospitals.csv'), index=False)
    dates = pd.date_range(START, periods=DAYS, freq='D')
    dow = dates.dayofweek.values
    weekend = (dow >= 5).astype(float)
    weekly = 1.0 - 0.18 * weekend - 0.05 * (dow == 4)
    annual = 1.0 + 0.06 * np.sin(2 * np.pi * (dates.dayofyear.values / 365.25))
    trend = 1.0 + 0.04 * (np.arange(DAYS) / DAYS)
    covid = covid_factor(dates)
    holidays = np.zeros(DAYS)
    for yr in range(3):
        hd = RNG.choice(np.arange(yr * 365, (yr + 1) * 365), size=8, replace=False)
        holidays[hd] = 1.0
    recs = []
    for _, h in hosp.iterrows():
        beds, occ0 = (h['beds'], h['base_occupancy'])
        occ = np.clip(occ0 * weekly * annual * trend * covid * RNG.lognormal(0, 0.06, DAYS) * (1 - 0.25 * holidays), 0.2, 1.2)
        inflow = np.round(beds * occ * RNG.uniform(0.9, 1.1)).astype(int)
        fr = TYPE_FRACS[h['htype']]
        spikes = np.ones(DAYS)
        for dd in RNG.choice(DAYS, size=RNG.integers(3, 8), replace=False):
            spikes[dd] = RNG.uniform(1.4, 2.2)
        total_waste = beds * occ * TOTAL_RATE * CALIB * RNG.lognormal(0, 0.08, DAYS) * spikes
        streams = {s: np.clip(total_waste * fr[s] * RNG.lognormal(0, 0.06, DAYS), 0, None) for s in fr}
        total = sum(streams.values())
        for k in range(DAYS):
            recs.append({'hospital_id': h['hospital_id'], 'date': dates[k].date().isoformat(), 'beds': beds, 'category': h['category'], 'htype': h['htype'], 'dow': int(dow[k]), 'is_weekend': int(weekend[k]), 'is_holiday': int(holidays[k]), 'patient_inflow': int(inflow[k]), 'waste_kg': round(float(total[k]), 2), 'infectious_kg': round(float(streams['infectious'][k]), 2), 'sharps_kg': round(float(streams['sharps'][k]), 2), 'pathological_kg': round(float(streams['pathological'][k]), 2), 'general_kg': round(float(streams['general'][k] + streams['pharma'][k]), 2)})
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(OUT, 'waste_timeseries.csv'), index=False)
    g = df.groupby('category')['waste_kg'].agg(['mean', 'min', 'max']).round(1)
    lines = [f'hospitals={N_HOSP}  days={DAYS}  rows={len(df)}  span={dates[0].date()}..{dates[-1].date()}', '', 'daily waste_kg per hospital category:', g.to_string(), '', f"overall daily total (all hospitals) mean = {df.groupby('date')['waste_kg'].sum().mean():.0f} kg"]
    summary = '\n'.join(lines)
    open(os.path.join(OUT, 'summary.txt'), 'w').write(summary + '\n')
    print(summary)
    print('\nwritten ->', OUT)
if __name__ == '__main__':
    main()
