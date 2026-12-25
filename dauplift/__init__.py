"""Decision-aware uplift modelling: learners, metrics and decision audits."""

from .learners import ClassTransformation, SLearner, TLearner, XLearner
from .metrics import (
    net_benefit_curve,
    policy_profit,
    qini_coefficient,
    qini_curve,
    uplift_at_k,
)
from .simulate import make_rct

__all__ = [
    "ClassTransformation",
    "SLearner",
    "TLearner",
    "XLearner",
    "make_rct",
    "net_benefit_curve",
    "policy_profit",
    "qini_coefficient",
    "qini_curve",
    "uplift_at_k",
]
__version__ = "0.1.0"
