"""Experiments for RQ1, RQ2 and RQ3 on the NGAFID maintenance benchmark.

Every experiment reuses the same 161 summary features (7 statistics x 23 sensors),
the same two models and the same out-of-fold protocol, so the comparisons are fair.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SENSORS = ['volt1', 'volt2', 'amp1', 'amp2', 'FQtyL', 'FQtyR', 'E1 FFlow', 'E1 OilT',
           'E1 OilP', 'E1 RPM', 'E1 CHT1', 'E1 CHT2', 'E1 CHT3', 'E1 CHT4', 'E1 EGT1',
           'E1 EGT2', 'E1 EGT3', 'E1 EGT4', 'OAT', 'IAS', 'VSpd', 'NormAc', 'AltMSL']
N_SENSORS = len(SENSORS)
N_STATS = 7  # mean, std, min, q25, q50, q75, max -- in this order

# 'throttle' is what the pilot commands: these read like engine sensors, but they are a
# choice the pilot made, not a symptom of the engine.
GROUPS = {
    'electrical': [0, 1, 2, 3],
    'fuel':       [4, 5],
    'throttle':   [6, 9],                                   # E1 FFlow, E1 RPM
    'engine':     [7, 8, 10, 11, 12, 13, 14, 15, 16, 17],   # oil, CHT, EGT
    'context':    [18, 19, 20, 21, 22],
}

SETS = {
    'all sensors':            list(range(N_SENSORS)),
    'engine only':            GROUPS['engine'],
    'context only':           GROUPS['context'],
    'throttle only':          GROUPS['throttle'],
    'engine + throttle':      GROUPS['engine'] + GROUPS['throttle'],
    'everything but context': [k for k in range(N_SENSORS) if k not in GROUPS['context']],
}


# --------------------------------------------------------------------------- features
def cols_for(sensor_idx):
    """Feature columns for a list of sensor indices.

    summary_features concatenates 7 blocks of 23 values, so the column holding
    statistic s of sensor k is s * 23 + k.
    """
    return np.array(sorted(s * N_SENSORS + k for s in range(N_STATS) for k in sensor_idx))


def models():
    return {
        'logreg': make_pipeline(
            SimpleImputer(strategy='median'), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight='balanced')),
        'rf': make_pipeline(
            SimpleImputer(strategy='median'),
            RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                   class_weight='balanced', n_jobs=-1, random_state=0)),
    }


# --------------------------------------------------------------------------- protocol
def oof_predictions(X, y, folds, cols, which=None):
    """Out-of-fold scores: every flight is scored by a model that never saw it.

    Folds whose test part holds a single class are skipped and reported, because AUROC
    is not defined there.
    """
    names = list(models()) if which is None else list(which)
    out = {n: np.full(len(y), np.nan) for n in names}
    skipped = []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            skipped.append(int(f))
            continue
        for n in names:
            m = models()[n]
            m.fit(X[tr][:, cols], y[tr])
            out[n][te] = m.predict_proba(X[te][:, cols])[:, 1]
    return out, skipped


def boot_ci(y, score, n=1000, seed=0):
    """Bootstrap CI for AUROC, resampling each class separately."""
    ok = np.isfinite(score)
    y, score = y[ok], score[ok]
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = np.empty(n)
    for b in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        vals[b] = roc_auc_score(y[idx], score[idx])
    return np.percentile(vals, [2.5, 97.5])


def _summary(y, score, folds):
    ok = np.isfinite(score)
    per_fold = []
    for f in np.unique(folds[ok]):
        s = ok & (folds == f)
        if len(np.unique(y[s])) == 2:
            per_fold.append(roc_auc_score(y[s], score[s]))
    return (roc_auc_score(y[ok], score[ok]),
            float(np.std(per_fold)) if per_fold else np.nan,
            float(((score[ok] > 0.5) == (y[ok] == 1)).mean()),
            int(ok.sum()))


# --------------------------------------------------------------------------- RQ1
def run_rq1(X, y, folds, sets=SETS, n_boot=1000, verbose=True):
    rows, preds = [], {}
    for label, sensor_idx in sets.items():
        cols = cols_for(sensor_idx)
        oof, _ = oof_predictions(X, y, folds, cols)
        for name, score in oof.items():
            auc, sd, acc, n = _summary(y, score, folds)
            lo, hi = boot_ci(y, score, n_boot)
            rows.append({'sensor_set': label, 'n_sensors': len(sensor_idx), 'model': name,
                         'AUROC': round(auc, 4), 'ci95_low': round(lo, 4), 'ci95_high': round(hi, 4),
                         'sd_across_folds': round(sd, 4), 'accuracy': round(acc, 4)})
            preds[(label, name)] = score
        if verbose:
            print(f'  {label:<24} done')
    return pd.DataFrame(rows), preds


def recall_by_n_before(y, score, n_before, thr=0.5):
    """Recall among pre-repair flights, split by how many flights before the repair."""
    sel = (y == 1) & np.isfinite(n_before) & np.isfinite(score)
    df = pd.DataFrame({'n_before': np.asarray(n_before)[sel].clip(max=6),
                       'caught': (score[sel] > thr).astype(int)})
    g = df.groupby('n_before')['caught'].agg(['mean', 'count'])
    return g.rename(columns={'mean': 'recall', 'count': 'flights'})


# --------------------------------------------------------------------------- RQ2
def issue_hierarchy(h):
    """Hierarchy group of each flight's maintenance EVENT.

    In the header, hclass carries the hierarchy only on pre-repair rows; post-repair rows
    all read 0. Grouping on that raw column would put every post-repair flight in one
    group, leaving folds with a single class. So the hierarchy is taken from the
    pre-repair rows of each issue class and applied to every flight of that class.
    """
    before = h['before_after'].values == 1
    mapping = (pd.DataFrame({'class': h['class'].values[before], 'h': h['hclass'].values[before]})
               .groupby('class')['h'].agg(lambda s: s.value_counts().index[0]))
    return pd.Series(h['class'].values).map(mapping).values


def group_folds(groups, n_splits, y):
    """Fold index per row such that a whole group never straddles train and test."""
    g = np.asarray(groups)
    n_splits = min(n_splits, len(np.unique(g)))
    f = np.empty(len(g), dtype=int)
    for i, (_, te) in enumerate(GroupKFold(n_splits=n_splits).split(np.zeros(len(g)), y, groups=g)):
        f[te] = i
    return f


def rq2_splits(h):
    """Three ways of splitting, from the authors' to the strictest."""
    y = (h['before_after'].values == 1).astype(int)
    return {
        "authors' folds":        np.asarray(h['fold'].values),
        'grouped by issue type': group_folds(h['class'].values, 5, y),
        'leave-hierarchy-out':   group_folds(issue_hierarchy(h), 5, y),
    }


def run_rq2(X, y, splits, sensor_set='all sensors', n_boot=1000, verbose=True):
    cols = cols_for(SETS[sensor_set])
    rows, preds = [], {}
    for label, folds in splits.items():
        oof, skipped = oof_predictions(X, y, folds, cols)
        for name, score in oof.items():
            auc, sd, acc, n = _summary(y, score, folds)
            lo, hi = boot_ci(y, score, n_boot)
            rows.append({'split': label, 'n_folds': int(len(np.unique(folds))), 'model': name,
                         'AUROC': round(auc, 4), 'ci95_low': round(lo, 4), 'ci95_high': round(hi, 4),
                         'sd_across_folds': round(sd, 4), 'accuracy': round(acc, 4),
                         'flights_scored': n, 'folds_skipped': len(skipped)})
            preds[(label, name)] = score
        if verbose:
            print(f'  {label:<24} done' + (f'  (skipped folds: {skipped})' if skipped else ''))
    return pd.DataFrame(rows), preds


def fold_sizes(splits, y):
    """How big and how balanced each fold is. A tiny or one-sided fold is a warning."""
    rows = []
    for label, folds in splits.items():
        for f in np.unique(folds):
            s = folds == f
            rows.append({'split': label, 'fold': int(f), 'flights': int(s.sum()),
                         'share positive': round(float(y[s].mean()), 3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- RQ3
def permutation_drop(X, y, folds, sensor_groups, n_repeats=5, seed=0, model='rf'):
    """AUROC lost when a group of sensors is shuffled in the held-out fold.

    The model is trained once per fold on the untouched training part; shuffling happens
    only in the test part, so this measures what the fitted model actually relies on.
    """
    rng = np.random.default_rng(seed)
    cols_all = cols_for(list(range(N_SENSORS)))
    base, drops = [], {g: [] for g in sensor_groups}
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        m = models()[model]
        m.fit(X[tr][:, cols_all], y[tr])
        Xte = X[te][:, cols_all]
        base_auc = roc_auc_score(y[te], m.predict_proba(Xte)[:, 1])
        base.append(base_auc)
        for gname, sensor_idx in sensor_groups.items():
            # positions of this group's features inside cols_all
            take = np.flatnonzero(np.isin(cols_all, cols_for(sensor_idx)))
            losses = []
            for _ in range(n_repeats):
                Xp = Xte.copy()
                Xp[:, take] = Xp[rng.permutation(len(Xp))][:, take]
                losses.append(base_auc - roc_auc_score(y[te], m.predict_proba(Xp)[:, 1]))
            drops[gname].append(float(np.mean(losses)))
    out = pd.DataFrame({'group': list(drops),
                        'n_sensors': [len(sensor_groups[g]) for g in drops],
                        'AUROC_drop': [round(float(np.mean(v)), 4) for v in drops.values()],
                        'sd_across_folds': [round(float(np.std(v)), 4) for v in drops.values()]})
    return out.sort_values('AUROC_drop', ascending=False).reset_index(drop=True), float(np.mean(base))


def per_sensor_drop(X, y, folds, n_repeats=3, seed=0):
    """Same as permutation_drop, one sensor at a time."""
    single = {SENSORS[k]: [k] for k in range(N_SENSORS)}
    tab, base = permutation_drop(X, y, folds, single, n_repeats=n_repeats, seed=seed)
    return tab.rename(columns={'group': 'sensor'}).drop(columns='n_sensors'), base
