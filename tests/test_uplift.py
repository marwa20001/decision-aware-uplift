import numpy as np
import pandas as pd
import pytest

from dauplift import ClassTransformation, SLearner, TLearner, XLearner, make_rct
from dauplift.audit import break_even_policy, decision_audit, explanation_stability
from dauplift.data import load_hillstrom
from dauplift.metrics import (
    net_benefit_curve,
    policy_profit,
    qini_coefficient,
    qini_curve,
    true_policy_profit,
    uplift_at_k,
)


@pytest.fixture(scope="module")
def rct():
    return make_rct(n=6000, seed=1)


def test_simulation_shapes_and_effects(rct):
    assert rct.X.shape == (6000, 8)
    assert set(np.unique(rct.treatment)) == {0, 1}
    # some customers are hurt by the campaign ("sleeping dogs")
    assert (rct.true_uplift < 0).any() and (rct.true_uplift > 0).any()


@pytest.mark.parametrize("cls", [SLearner, TLearner, XLearner, ClassTransformation])
def test_learners_recover_positive_signal(rct, cls):
    m = cls().fit(rct.X, rct.treatment, rct.y)
    u = m.predict_uplift(rct.X)
    assert u.shape == (6000,)
    assert np.corrcoef(u, rct.true_uplift)[0, 1] > 0.2


def test_learner_input_validation():
    X = np.zeros((4, 2))
    with pytest.raises(ValueError):
        TLearner().fit(X, [1, 1, 1, 1], [0, 1, 0, 1])
    with pytest.raises(ValueError):
        TLearner().fit(X, [0, 1, 2, 1], [0, 1, 0, 1])


def test_qini_perfect_ranking_beats_random(rct):
    perfect = qini_coefficient(rct.true_uplift, rct.treatment, rct.y)
    rng = np.random.default_rng(0)
    random = qini_coefficient(rng.random(len(rct.y)), rct.treatment, rct.y)
    assert perfect > random


def test_qini_curve_endpoints():
    frac, q = qini_curve([0.3, 0.2, 0.1, 0.0], [1, 0, 1, 0], [1, 0, 0, 0])
    assert frac[0] == 0 and frac[-1] == 1
    assert q[0] == 0
    assert q[-1] == pytest.approx(1.0)  # 1 treated conversion - 0 control


def test_uplift_at_k_and_profit():
    u = np.array([4, 3, 2, 1])
    t = np.array([1, 0, 1, 0])
    y = np.array([1, 0, 0, 0])
    assert uplift_at_k(u, t, y, 0.5) == pytest.approx(1.0)
    target = np.array([True, True, False, False])
    assert policy_profit(target, t, y, margin=10, cost=1) == pytest.approx(2 * (1.0 * 10 - 1))
    with pytest.raises(ValueError):
        uplift_at_k(u, t, y, 0)


def test_true_profit_and_break_even():
    tau = np.array([0.1, 0.02, -0.05])
    target = break_even_policy(tau, margin=1.0, cost=0.03)
    assert target.tolist() == [True, False, False]
    assert true_policy_profit(target, tau, 1.0, 0.03) == pytest.approx(0.07)


def test_net_benefit_curve_length(rct):
    frac, prof = net_benefit_curve(rct.true_uplift, rct.treatment, rct.y, 1.0, 0.02, [0.1, 0.5, 1.0])
    assert len(frac) == len(prof) == 3


def test_decision_audit_oracle_is_upper_bound(rct):
    preds = {"truth": rct.true_uplift, "noise": np.random.default_rng(2).normal(size=len(rct.y))}
    rows, qini = decision_audit(preds, rct.true_uplift, rct.treatment, rct.y, [0.02, 0.05])
    for r in rows:
        assert r["oracle_profit"] >= max(r["profits"].values()) - 1e-9
        assert r["regret_of_qini_choice"] >= 0
    assert set(qini) == {"truth", "noise"}


def test_explanation_stability_runs(rct):
    res = explanation_stability(TLearner, rct.X[:2000], rct.treatment[:2000], rct.y[:2000], 1.0, 0.03, n_boot=3)
    assert res["importances"].shape == (3, 8)
    assert -1 <= res["mean_spearman"] <= 1
    assert 0 < res["top_feature_agreement"] <= 1


def test_load_hillstrom(tmp_path):
    df = pd.DataFrame(
        {
            "recency": [1, 2, 3, 4],
            "history_segment": ["1) $0 - $100"] * 4,
            "history": [10.0, 20.0, 30.0, 40.0],
            "mens": [1, 0, 1, 0],
            "womens": [0, 1, 0, 1],
            "zip_code": ["Urban", "Rural", "Surburban", "Urban"],
            "newbie": [0, 1, 0, 1],
            "channel": ["Web", "Phone", "Web", "Multichannel"],
            "segment": ["Womens E-Mail", "No E-Mail", "Mens E-Mail", "No E-Mail"],
            "visit": [1, 0, 1, 0],
            "conversion": [0, 0, 0, 0],
            "spend": [0.0, 0.0, 0.0, 0.0],
        }
    )
    p = tmp_path / "h.csv"
    df.to_csv(p, index=False)
    X, t, y = load_hillstrom(p)
    assert len(X) == 3 and t.tolist() == [1, 0, 0] and y.tolist() == [1, 0, 0]


def test_ensemble_base_estimator_is_accepted(rct):
    from sklearn.ensemble import GradientBoostingClassifier

    gbm = GradientBoostingClassifier(n_estimators=20, random_state=0)
    for cls in (TLearner, XLearner, ClassTransformation):
        m = cls(gbm).fit(rct.X[:1500], rct.treatment[:1500], rct.y[:1500])
        assert m.predict_uplift(rct.X[:5]).shape == (5,)
