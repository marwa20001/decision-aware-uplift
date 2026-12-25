"""Simulated randomised campaigns with a known individual treatment effect.

Real uplift datasets never reveal the true effect for a customer, so model
choices cannot be checked against ground truth. A simulation with a known
effect lets us measure the *regret* of a targeting policy exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class RCT:
    X: np.ndarray
    treatment: np.ndarray
    y: np.ndarray
    p_control: np.ndarray
    p_treated: np.ndarray
    feature_names: list[str]

    @property
    def true_uplift(self) -> np.ndarray:
        return self.p_treated - self.p_control


def make_rct(
    n: int = 20_000,
    n_features: int = 8,
    treat_share: float = 0.5,
    base_rate: float = 0.08,
    seed: int | None = 0,
) -> RCT:
    """Generate a randomised trial with heterogeneous, partly negative uplift.

    * Features 0 and 1 drive the baseline purchase probability.
    * Features 2 and 3 drive the treatment effect (feature 3 creates a group
      of "sleeping dogs" for whom the campaign lowers conversion).
    * Remaining features are noise, so a good learner should ignore them.
    """
    if n_features < 4:
        raise ValueError("n_features must be at least 4")
    if not 0 < treat_share < 1:
        raise ValueError("treat_share must be between 0 and 1")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    intercept = np.log(base_rate / (1 - base_rate))
    base_logit = intercept + 0.8 * X[:, 0] - 0.5 * X[:, 1]
    effect_logit = 0.6 * np.tanh(X[:, 2]) + 0.4 - 0.7 * (X[:, 3] > 1.0)
    p_control = _sigmoid(base_logit)
    p_treated = _sigmoid(base_logit + effect_logit)
    treatment = (rng.random(n) < treat_share).astype(int)
    p = np.where(treatment == 1, p_treated, p_control)
    y = (rng.random(n) < p).astype(int)
    names = [f"x{i}" for i in range(n_features)]
    return RCT(X, treatment, y, p_control, p_treated, names)
