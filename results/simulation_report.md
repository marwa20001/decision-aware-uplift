# Simulation report

Simulated randomised campaign: n = 40000, seed = 7, 50/50 train/test split.
True average uplift in the test half: 0.0342.

## Ranking quality (test half, observed outcomes)

| Model | Qini coefficient | Uplift@30% | Corr. with true uplift |
|---|---|---|---|
| S-learner (logit) | 0.00671 | 0.0999 | 0.876 |
| T-learner (logit) | 0.00671 | 0.1001 | 0.876 |
| T-learner (GBM) | 0.00537 | 0.0854 | 0.739 |
| X-learner (GBM) | 0.00707 | 0.0895 | 0.860 |
| Class transformation (GBM) | 0.00474 | 0.0813 | 0.529 |

## Profit of the break-even policy (true effects, margin = 1)

| Cost / margin | Oracle | S-learner (logit) | T-learner (logit) | T-learner (GBM) | X-learner (GBM) | Class transformation (GBM) | Best | Regret of Qini choice |
|---|---|---|---|---|---|---|---|---|
| 0.01 | 663.7 | 635.8 | 635.8 | 579.4 | 629.9 | 557.7 | T-learner (logit) | 6.0 |
| 0.02 | 557.4 | 523.2 | 523.3 | 472.1 | 517.7 | 436.7 | T-learner (logit) | 5.6 |
| 0.04 | 391.6 | 350.4 | 350.6 | 308.5 | 344.3 | 255.3 | T-learner (logit) | 6.3 |
| 0.06 | 271.4 | 227.7 | 227.9 | 196.0 | 230.4 | 137.0 | X-learner (GBM) | 0.0 |
| 0.08 | 184.9 | 147.0 | 147.1 | 119.1 | 150.6 | 51.8 | X-learner (GBM) | 0.0 |

## Explanation stability near break-even (T-learner GBM, cost/margin = 0.04)

Customers in the near-break-even band: 4000; bootstrap refits: 8.
Mean pairwise Spearman correlation of feature-importance ranks: 0.864.
Share of refits that agree on the top feature: 0.88.

Mean permutation importance: x2=0.0390, x0=0.0346, x1=0.0299, x3=0.0169, x6=0.0099, x4=0.0097, x5=0.0088, x7=0.0081

