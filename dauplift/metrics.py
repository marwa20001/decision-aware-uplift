"""Ranking and decision metrics for uplift models.

Ranking metrics (Qini, uplift@k) only use observed outcomes, so they work on
real randomised data. Profit metrics translate a ranking into money by
pricing each targeted customer at a contact ``cost`` and each incremental
conversion at a ``margin``.
"""

from __future__ import annotations

import numpy as np


def _as_arrays(uplift, treatment, y):
    u = np.asarray(uplift, dtype=float)
    t = np.asarray(treatment).astype(int)
    y = np.asarray(y, dtype=float)
    if not (len(u) == len(t) == len(y)):
        raise ValueError("inputs must have the same length")
    return u, t, y


def qini_curve(uplift, treatment, y):
    """Return (fraction targeted, Qini value) at every cut-off.

    Qini(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k), where Y and N are cumulative
    conversions and counts among the k highest-scored customers.
    """
    u, t, y = _as_arrays(uplift, treatment, y)
    order = np.argsort(-u, kind="mergesort")
    t, y = t[order], y[order]
    n_t = np.cumsum(t)
    n_c = np.cumsum(1 - t)
    y_t = np.cumsum(y * t)
    y_c = np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(n_c > 0, y_c * n_t / n_c, 0.0)
    q = np.concatenate([[0.0], y_t - scaled])
    frac = np.arange(len(q)) / len(u)
    return frac, q


def qini_coefficient(uplift, treatment, y):
    """Area between the Qini curve and the random-targeting line, per customer."""
    frac, q = qini_curve(uplift, treatment, y)
    random_line = frac * q[-1]
    return float(np.trapezoid(q - random_line, frac) / max(len(q) - 1, 1))


def uplift_at_k(uplift, treatment, y, k: float = 0.3):
    """Observed treated minus control conversion rate in the top ``k`` share."""
    if not 0 < k <= 1:
        raise ValueError("k must be in (0, 1]")
    u, t, y = _as_arrays(uplift, treatment, y)
    top = np.argsort(-u, kind="mergesort")[: max(1, int(round(k * len(u))))]
    tt, yy = t[top], y[top]
    if tt.sum() == 0 or (1 - tt).sum() == 0:
        return float("nan")
    return float(yy[tt == 1].mean() - yy[tt == 0].mean())


def policy_profit(target, treatment, y, margin: float, cost: float):
    """Estimated incremental profit of contacting the ``target`` customers.

    Uses the treated/control conversion difference inside the targeted group,
    which is unbiased under randomisation.
    """
    target = np.asarray(target, dtype=bool)
    t = np.asarray(treatment).astype(int)[target]
    y = np.asarray(y, dtype=float)[target]
    n = int(target.sum())
    if n == 0:
        return 0.0
    if t.sum() == 0 or (1 - t).sum() == 0:
        return float("nan")
    lift = y[t == 1].mean() - y[t == 0].mean()
    return float(n * (lift * margin - cost))


def true_policy_profit(target, true_uplift, margin: float, cost: float):
    """Exact profit of a policy when the individual effect is known (simulation)."""
    target = np.asarray(target, dtype=bool)
    tau = np.asarray(true_uplift, dtype=float)
    return float(np.sum(tau[target] * margin - cost))


def net_benefit_curve(uplift, treatment, y, margin: float, cost: float, fractions=None):
    """Estimated profit of targeting the top share of customers, per share."""
    u, t, y = _as_arrays(uplift, treatment, y)
    fractions = np.linspace(0.05, 1.0, 20) if fractions is None else np.asarray(fractions)
    order = np.argsort(-u, kind="mergesort")
    out = []
    for f in fractions:
        mask = np.zeros(len(u), dtype=bool)
        mask[order[: max(1, int(round(f * len(u))))]] = True
        out.append(policy_profit(mask, t, y, margin, cost))
    return fractions, np.array(out)
