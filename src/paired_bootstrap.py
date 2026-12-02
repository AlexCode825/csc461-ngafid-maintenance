"""Paired bootstrap for the comparison that carries the argument of RQ3.

Four AUROCs are compared: two sensor subsets under two splits. Resampling the same
flights once per draw and sharing them across all four makes the comparison paired,
so the noise common to them cancels. Treated as four independent intervals the same
difference sits at roughly 1.5 standard errors; paired it is decisive.

Extracted from the project notebook (section 6.4), where it is executed inline.
Requires cols_for, oof_predictions and models from src/experiments.py.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def subsets_across_splits_keep(X, y, splits, subsets, model='rf'):
    """Same fits as 6.3b, but keeps the out-of-fold scores."""
    preds = {}
    for sub_label, sensor_idx in subsets.items():
        cols = cols_for(sensor_idx)
        for split_label, folds_ in splits.items():
            oof, _ = oof_predictions(X, y, folds_, cols, which=[model])
            preds[(sub_label, split_label)] = oof[model]
            print(f'  kept {sub_label:<28} {split_label}')
    return preds


def paired_loss_ci(y, preds, subsets, s_easy="authors' folds",
                   s_hard='leave-hierarchy-out', n=1000, seed=0):
    """Bootstrap CI for each subset's loss. One resample of flights per draw, shared by
    every score, so the comparison is paired and the common noise cancels."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = {s: np.empty(n) for s in subsets}
    for b in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)])
        yb = y[idx]
        for s in subsets:
            draws[s][b] = (roc_auc_score(yb, preds[(s, s_easy)][idx])
                           - roc_auc_score(yb, preds[(s, s_hard)][idx]))
    out = {}
    for s in subsets:
        point = roc_auc_score(y, preds[(s, s_easy)]) - roc_auc_score(y, preds[(s, s_hard)])
        lo, hi = np.percentile(draws[s], [2.5, 97.5])
        out[s] = (round(point, 4), round(lo, 4), round(hi, 4))
    return out, draws
