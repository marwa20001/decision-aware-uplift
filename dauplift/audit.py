"""Decision audit for uplift models.

Three questions a ranking metric alone cannot answer:

1. **Net benefit across prices.** Which model earns the most once a contact
   costs something, and does the answer change with the cost-to-margin ratio?
2. **Regret of Qini-based selection.** If we pick the model with the best
   Qini coefficient, how much profit do we give up compared with the model
   that is actually most profitable at the business's price point?
3. **Explanation stability near break-even.** For customers whose predicted
   uplift is close to the targeting threshold, do feature importances stay
   the same when the model is refit on bootstrap samples?
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np
from scipy.stats import spearmanr

from .metrics import qini_coefficient, true_policy_profit


def break_even_policy(uplift, margin: float, cost: float):
    """Target a customer when expected incremental margin exceeds the cost."""
    return np.asarray(uplift, dtype=float) * margin > cost


def decision_audit(predictions: dict, true_uplift, treatment, y, ratios, margin: float = 1.0):
    """Compare models by Qini and by true profit over cost/margin ratios.

    Returns a list of dict rows, one per ratio, with each model's profit,
    the oracle profit, the profit-maximising model, the Qini winner and the
    regret of choosing by Qini.
    """
    qini = {m: qini_coefficient(u, treatment, y) for m, u in predictions.items()}
    qini_winner = max(qini, key=qini.get)
    rows = []
    for r in ratios:
        cost = r * margin
        oracle = true_policy_profit(
            break_even_policy(true_uplift, margin, cost), true_uplift, margin, cost
        )
        profits = {
            m: true_policy_profit(break_even_policy(u, margin, cost), true_uplift, margin, cost)
            for m, u in predictions.items()
        }
        best = max(profits, key=profits.get)
        rows.append(
            {
                "cost_to_margin": r,
                "oracle_profit": oracle,
                "profits": profits,
                "best_model": best,
                "qini_winner": qini_winner,
                "regret_of_qini_choice": profits[best] - profits[qini_winner],
            }
        )
    return rows, qini


def _perm_importance(model, X, rng):
    base = model.predict_uplift(X)
    imp = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        Xp = X.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        imp[j] = np.mean(np.abs(model.predict_uplift(Xp) - base))
    return imp


def explanation_stability(
    make_model: Callable[[], object],
    X,
    treatment,
    y,
    margin: float,
    cost: float,
    n_boot: int = 10,
    band: float = 0.2,
    seed: int = 0,
):
    """Bootstrap stability of feature importance for near-break-even customers.

    The near-break-even group is the ``band`` share of customers whose
    reference-model uplift is closest to ``cost / margin``. Importance is the
    mean absolute change in predicted uplift when one feature is permuted.

    Returns a dict with the importance matrix (n_boot x n_features), the mean
    pairwise Spearman rank correlation and the share of refits that agree on
    the top feature.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    t = np.asarray(treatment).astype(int)
    y = np.asarray(y).astype(int)
    ref = make_model().fit(X, t, y)
    gap = np.abs(ref.predict_uplift(X) - cost / margin)
    near = np.argsort(gap)[: max(10, int(band * len(X)))]
    X_near = X[near]
    imps = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        m = make_model().fit(X[idx], t[idx], y[idx])
        imps.append(_perm_importance(m, X_near, rng))
    imps = np.array(imps)
    rhos = [spearmanr(a, b).statistic for a, b in combinations(imps, 2)]
    tops = imps.argmax(axis=1)
    top_agree = float(np.mean(tops == np.bincount(tops).argmax()))
    return {
        "importances": imps,
        "mean_spearman": float(np.nanmean(rhos)) if rhos else float("nan"),
        "top_feature_agreement": top_agree,
        "n_near": len(near),
    }
