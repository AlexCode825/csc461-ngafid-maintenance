"""Sections 6.3, 7 and 8: the oil-pressure confound, binary quality, and the multiclass tasks.

Everything here reuses the names defined in the experiment-code cell: SENSORS, GROUPS,
N_SENSORS, N_STATS, cols_for, models, oof_predictions, boot_ci, issue_hierarchy, rq2_splits.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_fscore_support,
                             recall_score, roc_auc_score, roc_curve)

STAT_NAMES = ['mean', 'std', 'min', 'q25', 'q50', 'q75', 'max']


def stat_col(sensor_name, stat='mean'):
    """Column index of one statistic of one sensor in the 161-feature matrix."""
    return STAT_NAMES.index(stat) * N_SENSORS + SENSORS.index(sensor_name)


# ------------------------------------------------------- 6.3a: shift by fault family
def family_names(h, hier):
    """A readable name per hierarchy: the most common issue label among its pre-repair rows."""
    before = h['before_after'].values == 1
    out = {}
    for hc in sorted(pd.unique(hier)):
        sel = before & (hier == hc)
        lab = h.loc[sel, 'label']
        out[int(hc)] = lab.value_counts().index[0] if len(lab) else 'unknown'
    return out


def shift_by_family(X, y, h, sensor_names=('E1 OilP', 'E1 OilT', 'E1 CHT1', 'AltMSL'), stat='mean'):
    """Before/after difference of one statistic, per fault family.

    A fault-specific symptom should move for the families it belongs to and not for the
    others. A service artefact moves the same way everywhere.
    """
    hier = issue_hierarchy(h)
    names = family_names(h, hier)
    rows = []
    for name in sensor_names:
        v = X[:, stat_col(name, stat)]
        for hc in sorted(pd.unique(hier)):
            sel = (hier == hc) & np.isfinite(v)
            b, a = v[sel & (y == 1)], v[sel & (y == 0)]
            if len(b) < 20 or len(a) < 20:
                continue
            sd = np.sqrt((b.var(ddof=1) * (len(b) - 1) + a.var(ddof=1) * (len(a) - 1))
                         / (len(b) + len(a) - 2))
            rows.append({'sensor': name, 'hierarchy': int(hc), 'family': names[int(hc)],
                         'before': round(float(b.mean()), 2), 'after': round(float(a.mean()), 2),
                         'diff (before-after)': round(float(b.mean() - a.mean()), 2),
                         "Cohen's d": round(float((b.mean() - a.mean()) / sd), 3) if sd > 0 else np.nan,
                         'n_before': len(b), 'n_after': len(a)})
    return pd.DataFrame(rows)


# ------------------------------------------------------- 6.3b: does OilP survive the hard splits?
def subsets_across_splits(X, y, splits, subsets, n_boot=500, model='rf'):
    """AUROC of each sensor subset under each split. A fault-specific symptom should lose
    ground when whole fault families are held out; a general condition proxy should not."""
    rows = []
    for sub_label, sensor_idx in subsets.items():
        cols = cols_for(sensor_idx)
        for split_label, folds_ in splits.items():
            oof, _ = oof_predictions(X, y, folds_, cols, which=[model])
            score = oof[model]
            ok = np.isfinite(score)
            lo, hi = boot_ci(y, score, n_boot)
            rows.append({'subset': sub_label, 'n_sensors': len(sensor_idx), 'split': split_label,
                         'AUROC': round(roc_auc_score(y[ok], score[ok]), 4),
                         'ci95_low': round(lo, 4), 'ci95_high': round(hi, 4)})
            print(f'  {sub_label:<28} {split_label:<24} {rows[-1]["AUROC"]:.4f}')
    out = pd.DataFrame(rows)
    wide = out.pivot(index='subset', columns='split', values='AUROC')
    if "authors' folds" in wide.columns and 'leave-hierarchy-out' in wide.columns:
        wide['loss'] = (wide["authors' folds"] - wide['leave-hierarchy-out']).round(4)
    return out, wide.reset_index()


# ------------------------------------------------------- 7: binary quality
def quality_table(y, preds, labels, thr=0.5):
    """Precision, recall, F1 and specificity at one threshold, per model."""
    rows = []
    for lab in labels:
        s = preds[lab]
        ok = np.isfinite(s)
        yy, pred = y[ok], (s[ok] > thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yy, pred, labels=[0, 1]).ravel()
        p, r, f1, _ = precision_recall_fscore_support(yy, pred, average='binary', zero_division=0)
        rows.append({'model': lab, 'AUROC': round(roc_auc_score(yy, s[ok]), 4),
                     'accuracy': round((tp + tn) / len(yy), 4),
                     'precision': round(p, 4), 'recall': round(r, 4), 'F1': round(f1, 4),
                     'specificity': round(tn / (tn + fp), 4),
                     'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn)})
    return pd.DataFrame(rows)


def expected_cost(y, score, ratios=(1, 2, 5, 10, 20, 50)):
    """Threshold sweep. For each cost ratio R = cost(missed repair) / cost(false alarm),
    find the threshold with the lowest expected cost and compare it with never/always alerting."""
    ok = np.isfinite(score)
    yy, s = y[ok], score[ok]
    n_pos, n_neg = int((yy == 1).sum()), int((yy == 0).sum())
    grid = np.unique(np.round(np.linspace(0.01, 0.99, 197), 4))
    rows = []
    for R in ratios:
        costs = []
        for t in grid:
            pred = s > t
            fn = int(((yy == 1) & ~pred).sum())
            fp = int(((yy == 0) & pred).sum())
            costs.append(R * fn + fp)
        costs = np.array(costs, dtype=float)
        best = int(costs.argmin())
        never, always = R * n_pos, float(n_neg)          # alert nobody / alert everybody
        rows.append({'cost ratio R': R, 'best threshold': float(grid[best]),
                     'cost of model': float(costs[best]),
                     'cost of never alerting': float(never),
                     'cost of always alerting': float(always),
                     'saving vs best trivial': round(1 - costs[best] / min(never, always), 4)})
    return pd.DataFrame(rows), grid


# ------------------------------------------------------- 8: multiclass
def oof_multiclass(X, y_multi, folds, cols, model='rf'):
    """Out-of-fold predicted labels for a multiclass target."""
    pred = np.full(len(y_multi), -1)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        m = models()[model]
        m.fit(X[tr][:, cols], y_multi[tr])
        pred[te] = m.predict(X[te][:, cols])
    return pred


def multiclass_report(y_true, y_pred, name_of=None):
    """Macro-F1, accuracy, and per-class recall and support."""
    classes = np.unique(y_true)
    macro = f1_score(y_true, y_pred, average='macro', labels=classes, zero_division=0)
    weighted = f1_score(y_true, y_pred, average='weighted', labels=classes, zero_division=0)
    acc = float((y_true == y_pred).mean())
    rec = recall_score(y_true, y_pred, average=None, labels=classes, zero_division=0)
    p, _, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    per = pd.DataFrame({'class': classes,
                        'name': [name_of.get(int(c), '') if name_of else '' for c in classes],
                        'support': sup, 'recall': rec.round(4),
                        'precision': p.round(4), 'F1': f1.round(4)})
    head = {'accuracy': round(acc, 4), 'macro-F1': round(macro, 4),
            'weighted-F1': round(weighted, 4), 'n_classes': len(classes),
            'majority-class accuracy': round(float(pd.Series(y_true).value_counts(normalize=True).iloc[0]), 4)}
    return head, per.sort_values('support', ascending=False).reset_index(drop=True)


def class_names(h, col='target_class'):
    """Map each class code to its issue label, taken from the header."""
    out = {}
    for c, g in h.groupby(col):
        lab = g['label'].value_counts()
        out[int(c)] = 'after repair' if int(c) == 0 and col == 'target_class' else (
            lab.index[0] if len(lab) else '')
    return out


def family_label_names(h):
    """Readable name per hclass value, from the pre-repair rows where hclass is meaningful."""
    before = h['before_after'].values == 1
    out = {}
    for hc, g in h[before].groupby('hclass'):
        lab = g['label'].value_counts()
        out[int(hc)] = lab.index[0] if len(lab) else ''
    return out
