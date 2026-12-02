"""RQ4: is the engine signal a property of the engine, or of how the aircraft was flown?"""
from sklearn.linear_model import LinearRegression

STATS = ['mean', 'std', 'min', 'q25', 'q50', 'q75', 'max']


def _prep(Xtr, Xte, cols):
    imp = SimpleImputer(strategy='median').fit(Xtr[:, cols])
    return imp.transform(Xtr[:, cols]), imp.transform(Xte[:, cols])


def oof_residual(X, y, folds, cols_target, cols_ctx, model='rf', return_r2=False):
    """Out-of-fold scores from residualised target features, plus out-of-fold R^2 per
    target feature (how much of that engine reading the flight conditions explain)."""
    score = np.full(len(y), np.nan)
    res = np.full((len(y), len(cols_target)), np.nan)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        Ctr, Cte = _prep(X[tr], X[te], cols_ctx)
        Ttr, Tte = _prep(X[tr], X[te], cols_target)
        sc = StandardScaler().fit(Ctr)
        lr = LinearRegression().fit(sc.transform(Ctr), Ttr)
        Rtr = Ttr - lr.predict(sc.transform(Ctr))
        Rte = Tte - lr.predict(sc.transform(Cte))
        res[te] = Rte
        m = models()[model]
        m.fit(Rtr, y[tr])
        score[te] = m.predict_proba(Rte)[:, 1]
    if not return_r2:
        return score
    T = SimpleImputer(strategy='median').fit_transform(X[:, cols_target])
    ss_res = np.nansum(res ** 2, axis=0)
    ss_tot = np.nansum((T - T.mean(axis=0)) ** 2, axis=0)
    return score, 1 - ss_res / ss_tot


def variance_table(r2, cols_target, sensor_idx):
    """R^2 laid out as sensors x statistics, so it reads like the feature matrix."""
    pos = {c: i for i, c in enumerate(cols_target)}
    rows = []
    for k in sensor_idx:
        row = {'sensor': SENSORS[k]}
        for s, name in enumerate(STATS):
            row[name] = round(float(r2[pos[s * N_SENSORS + k]]), 3)
        row['mean R2'] = round(float(np.mean([row[n] for n in STATS])), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def run_rq4(X, y, folds, n_boot=1000, verbose=True):
    """The ladder: raw engine, flight conditions alone, and engine with those removed."""
    eng, ctx = GROUPS['engine'], GROUPS['context']
    ctx_thr = GROUPS['context'] + GROUPS['throttle']
    c_eng, c_ctx, c_ct = cols_for(eng), cols_for(ctx), cols_for(ctx_thr)

    runs = {}
    raw, _ = oof_predictions(X, y, folds, c_eng, which=['rf'])
    runs['engine, raw'] = (raw['rf'], len(c_eng))
    o, _ = oof_predictions(X, y, folds, c_ctx, which=['rf'])
    runs['context only'] = (o['rf'], len(c_ctx))
    o, _ = oof_predictions(X, y, folds, c_ct, which=['rf'])
    runs['context + throttle only'] = (o['rf'], len(c_ct))
    runs['engine, context removed'] = (oof_residual(X, y, folds, c_eng, c_ctx), len(c_eng))
    s, r2 = oof_residual(X, y, folds, c_eng, c_ct, return_r2=True)
    runs['engine, context + throttle removed'] = (s, len(c_eng))

    rows = []
    for label, (sc, nf) in runs.items():
        ok = np.isfinite(sc)
        lo, hi = boot_ci(y, sc, n_boot)
        rows.append({'features': label, 'n_features': nf,
                     'AUROC': round(roc_auc_score(y[ok], sc[ok]), 4),
                     'ci95_low': round(lo, 4), 'ci95_high': round(hi, 4),
                     'accuracy': round(float(((sc[ok] > 0.5) == (y[ok] == 1)).mean()), 4)})
        if verbose:
            print(f'  {label:<36} {rows[-1]["AUROC"]:.4f}')
    return pd.DataFrame(rows), variance_table(r2, c_eng, eng), runs
