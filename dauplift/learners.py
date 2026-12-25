"""Meta-learners for uplift (conditional average treatment effect) estimation.

All learners share one interface::

    model.fit(X, treatment, y)
    model.predict_uplift(X)  # estimated P(y=1 | treated) - P(y=1 | control)
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression


def _check(X, treatment, y):
    X = np.asarray(X, dtype=float)
    treatment = np.asarray(treatment).astype(int)
    y = np.asarray(y).astype(int)
    if not (len(X) == len(treatment) == len(y)):
        raise ValueError("X, treatment and y must have the same length")
    if set(np.unique(treatment)) - {0, 1}:
        raise ValueError("treatment must be binary (0/1)")
    if treatment.min() == treatment.max():
        raise ValueError("both treated and control units are required")
    return X, treatment, y


class _Base:
    def __init__(self, base_estimator=None):
        self.base_estimator = (
            base_estimator if base_estimator is not None else LogisticRegression(max_iter=1000)
        )

    def predict_uplift(self, X):  # pragma: no cover - abstract
        raise NotImplementedError


class SLearner(_Base):
    """One model with the treatment flag as an extra feature."""

    def fit(self, X, treatment, y):
        X, treatment, y = _check(X, treatment, y)
        self.model_ = clone(self.base_estimator).fit(self._aug(X, treatment), y)
        return self

    @staticmethod
    def _aug(X, t):
        t = np.asarray(t, dtype=float).reshape(-1, 1)
        return np.hstack([X, t, X * t])

    def predict_uplift(self, X):
        X = np.asarray(X, dtype=float)
        ones, zeros = np.ones(len(X)), np.zeros(len(X))
        p1 = self.model_.predict_proba(self._aug(X, ones))[:, 1]
        p0 = self.model_.predict_proba(self._aug(X, zeros))[:, 1]
        return p1 - p0


class TLearner(_Base):
    """Separate outcome models for the treated and the control group."""

    def fit(self, X, treatment, y):
        X, treatment, y = _check(X, treatment, y)
        self.m1_ = clone(self.base_estimator).fit(X[treatment == 1], y[treatment == 1])
        self.m0_ = clone(self.base_estimator).fit(X[treatment == 0], y[treatment == 0])
        return self

    def predict_uplift(self, X):
        X = np.asarray(X, dtype=float)
        return self.m1_.predict_proba(X)[:, 1] - self.m0_.predict_proba(X)[:, 1]


class XLearner(_Base):
    """X-learner (Kuenzel et al., 2019) with a propensity-weighted blend."""

    def __init__(self, base_estimator=None, effect_estimator=None):
        super().__init__(base_estimator)
        if effect_estimator is None:
            effect_estimator = GradientBoostingRegressor(
                n_estimators=150, max_depth=3, learning_rate=0.05, random_state=0
            )
        self.effect_estimator = effect_estimator

    def fit(self, X, treatment, y):
        X, treatment, y = _check(X, treatment, y)
        t1, t0 = treatment == 1, treatment == 0
        m1 = clone(self.base_estimator).fit(X[t1], y[t1])
        m0 = clone(self.base_estimator).fit(X[t0], y[t0])
        d1 = y[t1] - m0.predict_proba(X[t1])[:, 1]
        d0 = m1.predict_proba(X[t0])[:, 1] - y[t0]
        self.tau1_ = clone(self.effect_estimator).fit(X[t1], d1)
        self.tau0_ = clone(self.effect_estimator).fit(X[t0], d0)
        self.propensity_ = float(t1.mean())  # randomised trial: constant
        return self

    def predict_uplift(self, X):
        X = np.asarray(X, dtype=float)
        g = self.propensity_
        return g * self.tau0_.predict(X) + (1 - g) * self.tau1_.predict(X)


class ClassTransformation(_Base):
    """Jaskowski and Jaroszewicz (2012) class-variable transformation.

    z = 1 if (treated and converted) or (control and not converted).
    Under balanced randomisation, uplift = 2 * P(z=1 | x) - 1. For unbalanced
    trials the transformed outcome is reweighted so the identity still holds.
    """

    def fit(self, X, treatment, y):
        X, treatment, y = _check(X, treatment, y)
        p = treatment.mean()
        z = ((treatment == 1) & (y == 1)) | ((treatment == 0) & (y == 0))
        w = np.where(treatment == 1, 0.5 / p, 0.5 / (1 - p))
        est = clone(self.base_estimator)
        try:
            est.fit(X, z.astype(int), sample_weight=w)
        except TypeError:
            est.fit(X, z.astype(int))
        self.model_ = est
        return self

    def predict_uplift(self, X):
        X = np.asarray(X, dtype=float)
        return 2 * self.model_.predict_proba(X)[:, 1] - 1
