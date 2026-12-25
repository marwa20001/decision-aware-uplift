"""Loader for the Hillstrom MineThatData e-mail campaign (2008).

The file is not redistributed here. Download
``Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv``
from the MineThatData blog and pass its path to :func:`load_hillstrom`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL = ["history_segment", "zip_code", "channel"]


def load_hillstrom(path, arm: str = "Womens E-Mail", outcome: str = "visit"):
    """Return X (DataFrame), treatment (0/1) and y for one e-mail arm vs control."""
    df = pd.read_csv(path)
    missing = {"segment", outcome, *NUMERIC, *CATEGORICAL} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    df = df[df["segment"].isin([arm, "No E-Mail"])].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no rows for arm {arm!r}")
    treatment = (df["segment"] == arm).astype(int).to_numpy()
    y = (df[outcome] > 0).astype(int).to_numpy()
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=float)
    return X, treatment, y.astype(np.int64)
