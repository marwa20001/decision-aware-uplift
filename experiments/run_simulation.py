"""Run the full decision audit on a simulated randomised campaign.

    python experiments/run_simulation.py --n 40000 --seed 7

Writes a Markdown report to results/simulation_report.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dauplift import ClassTransformation, SLearner, TLearner, XLearner, make_rct  # noqa: E402
from dauplift.audit import decision_audit, explanation_stability  # noqa: E402
from dauplift.metrics import uplift_at_k  # noqa: E402


def gbm():
    return GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--boot", type=int, default=8)
    ap.add_argument("--out", default="results/simulation_report.md")
    args = ap.parse_args(argv)

    d = make_rct(n=args.n, seed=args.seed)
    idx = np.arange(args.n)
    tr, te = train_test_split(idx, test_size=0.5, random_state=args.seed, stratify=d.treatment)

    models = {
        "S-learner (logit)": SLearner(),
        "T-learner (logit)": TLearner(),
        "T-learner (GBM)": TLearner(gbm()),
        "X-learner (GBM)": XLearner(gbm()),
        "Class transformation (GBM)": ClassTransformation(gbm()),
    }
    preds = {}
    for name, m in models.items():
        m.fit(d.X[tr], d.treatment[tr], d.y[tr])
        preds[name] = m.predict_uplift(d.X[te])

    ratios = [0.01, 0.02, 0.04, 0.06, 0.08]
    rows, qini = decision_audit(preds, d.true_uplift[te], d.treatment[te], d.y[te], ratios)

    lines = ["# Simulation report", ""]
    lines.append(f"Simulated randomised campaign: n = {args.n}, seed = {args.seed}, 50/50 train/test split.")
    lines.append(f"True average uplift in the test half: {d.true_uplift[te].mean():.4f}.")
    lines.append("")
    lines.append("## Ranking quality (test half, observed outcomes)")
    lines.append("")
    lines.append("| Model | Qini coefficient | Uplift@30% | Corr. with true uplift |")
    lines.append("|---|---|---|---|")
    for name, u in preds.items():
        corr = np.corrcoef(u, d.true_uplift[te])[0, 1]
        lines.append(
            f"| {name} | {qini[name]:.5f} | {uplift_at_k(u, d.treatment[te], d.y[te], 0.3):.4f} | {corr:.3f} |"
        )
    lines.append("")
    lines.append("## Profit of the break-even policy (true effects, margin = 1)")
    lines.append("")
    header = "| Cost / margin | Oracle | " + " | ".join(preds) + " | Best | Regret of Qini choice |"
    lines.append(header)
    lines.append("|" + "---|" * (len(preds) + 4))
    for r in rows:
        cells = " | ".join(f"{r['profits'][m]:.1f}" for m in preds)
        lines.append(
            f"| {r['cost_to_margin']:.2f} | {r['oracle_profit']:.1f} | {cells} | {r['best_model']} | {r['regret_of_qini_choice']:.1f} |"
        )
    lines.append("")
    stab = explanation_stability(
        lambda: TLearner(gbm()), d.X[tr], d.treatment[tr], d.y[tr], margin=1.0, cost=0.04, n_boot=args.boot
    )
    lines.append("## Explanation stability near break-even (T-learner GBM, cost/margin = 0.04)")
    lines.append("")
    lines.append(f"Customers in the near-break-even band: {stab['n_near']}; bootstrap refits: {args.boot}.")
    lines.append(f"Mean pairwise Spearman correlation of feature-importance ranks: {stab['mean_spearman']:.3f}.")
    lines.append(f"Share of refits that agree on the top feature: {stab['top_feature_agreement']:.2f}.")
    mean_imp = stab["importances"].mean(axis=0)
    order = np.argsort(-mean_imp)
    lines.append("")
    lines.append("Mean permutation importance: " + ", ".join(f"{d.feature_names[j]}={mean_imp[j]:.4f}" for j in order))
    lines.append("")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
