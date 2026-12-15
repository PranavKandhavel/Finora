# Finora evaluation report

Generated 2026-12-15 20:03:15 from commit `872cfbf9cc` by `python -m src.analysis.run_rigorous_evaluation`.

Test window 2022-12-29 to 2024-12-31 (504 trading days), 10 bps per unit traded. Sharpe and Sortino use excess returns over the 3-month T-bill (FRED DTB3), daily rate. RL rows: mean ± std over seeds [42, 101, 202, 303, 404].

## Test results

| Strategy | Sharpe | Sharpe 95% CI | Ann. return | Volatility | Max DD | Sortino | Avg. turnover |
|---|---|---|---|---|---|---|---|
| Buy & Hold | 1.49 | [0.19, 2.84] | 30.2% | 15.2% | -10.8% | 2.26 | 0.0010 |
| Equal Weight (Daily) | 1.07 | [-0.27, 2.43] | 19.2% | 12.7% | -10.7% | 1.54 | 0.0058 |
| Equal Weight (Monthly) | 1.09 | [-0.25, 2.47] | 19.6% | 12.6% | -10.8% | 1.58 | 0.0021 |
| Momentum 12-1 | 0.88 | [-0.38, 2.16] | 22.9% | 20.1% | -19.3% | 1.28 | 0.0113 |
| Minimum Variance | 0.34 | [-0.95, 1.69] | 8.4% | 11.2% | -13.2% | 0.47 | 0.0049 |
| Mean-Variance | 1.20 | [-0.14, 2.52] | 33.8% | 22.3% | -15.3% | 1.88 | 0.0158 |
| PPO (returns only) (α=0.25) | 0.76 ± 0.03 | [-0.57, 2.12]* | 14.8% ± 0.4% | 12.7% ± 0.0% | -11.6% ± 0.4% | 1.09 ± 0.04 | 0.0885 |
| PPO + GAT (α=0.25) | 0.89 ± 0.05 | [-0.43, 2.25]* | 16.7% ± 0.7% | 12.7% ± 0.0% | -11.0% ± 0.4% | 1.28 ± 0.07 | 0.0606 |
| PPO + GAT (free-form) (α=0) | 1.14 ± 0.29 | [0.30, 2.33]* | 40.1% ± 12.3% | 28.5% ± 1.3% | -18.0% ± 4.4% | 1.84 ± 0.55 | 0.4651 |
| PPO + GCN (α=0.25) | 0.82 ± 0.05 | [-0.50, 2.19]* | 15.7% ± 0.7% | 12.8% ± 0.1% | -11.4% ± 0.3% | 1.18 ± 0.07 | 0.0650 |
| PPO + Node features (α=0.25) | 0.80 ± 0.05 | [-0.52, 2.17]* | 15.3% ± 0.8% | 12.8% ± 0.0% | -11.7% ± 0.4% | 1.14 ± 0.08 | 0.0770 |
| PPO + Random GNN (α=0.25) | 0.89 ± 0.03 | [-0.44, 2.26]* | 16.7% ± 0.5% | 12.7% ± 0.0% | -11.4% ± 0.3% | 1.28 ± 0.05 | 0.0588 |
| Positive control: PPO + oracle (diagnostic) (α=1) | 8.87 ± 0.05 | [7.45, 10.39]* | 290.4% ± 10.2% | 15.0% ± 0.2% | -4.3% ± 0.2% | 21.93 ± 0.70 | 0.3777 |

\* CI of the 5-seed ensemble portfolio. Block-bootstrap CIs, 21-day blocks.

## Significance tests (Sharpe difference, paired block bootstrap)

PPO entries use the 5-seed ensemble. With this many comparisons, treat p-values near 0.05 with caution (no multiple-testing correction is applied).

| Comparison | ΔSharpe | 95% CI | p-value |
|---|---|---|---|
| PPO (returns only) vs Equal Weight (Daily) | -0.30 | [-0.40, -0.21] | 0.000 |
| PPO (returns only) vs Buy & Hold | -0.73 | [-1.46, +0.00] | 0.051 |
| PPO + GAT vs Equal Weight (Daily) | -0.17 | [-0.23, -0.11] | 0.000 |
| PPO + GAT vs Buy & Hold | -0.60 | [-1.32, +0.12] | 0.103 |
| PPO + GAT (free-form) vs Equal Weight (Daily) | +0.23 | [-0.74, +1.22] | 0.650 |
| PPO + GAT (free-form) vs Buy & Hold | -0.20 | [-1.03, +0.61] | 0.638 |
| PPO + GCN vs Equal Weight (Daily) | -0.24 | [-0.33, -0.15] | 0.000 |
| PPO + GCN vs Buy & Hold | -0.67 | [-1.42, +0.07] | 0.077 |
| PPO + Node features vs Equal Weight (Daily) | -0.27 | [-0.34, -0.19] | 0.000 |
| PPO + Node features vs Buy & Hold | -0.69 | [-1.42, +0.04] | 0.062 |
| PPO + Random GNN vs Equal Weight (Daily) | -0.17 | [-0.24, -0.11] | 0.000 |
| PPO + Random GNN vs Buy & Hold | -0.60 | [-1.33, +0.12] | 0.105 |
| Positive control: PPO + oracle (diagnostic) vs Equal Weight (Daily) | +7.84 | [+7.21, +8.63] | 0.000 |
| Positive control: PPO + oracle (diagnostic) vs Buy & Hold | +7.41 | [+6.61, +8.38] | 0.000 |
| PPO + GCN vs PPO (returns only) | +0.06 | [-0.05, +0.16] | 0.257 |
| PPO + GAT vs PPO (returns only) | +0.13 | [+0.05, +0.21] | 0.001 |
| PPO + Random GNN vs PPO (returns only) | +0.13 | [+0.04, +0.22] | 0.005 |
| PPO + Node features vs PPO (returns only) | +0.04 | [-0.04, +0.11] | 0.348 |
| PPO + GAT vs PPO + Node features | +0.10 | [+0.03, +0.16] | 0.004 |
| PPO + GAT vs PPO + Random GNN | +0.00 | [-0.05, +0.06] | 0.934 |

## Validation-only alpha selection

| Variant | α=0.25 | α=0.5 | α=1 | Selected |
|---|---|---|---|---|
| PPO (returns only) | -0.25 | -0.45 | -0.60 | 0.25 |
| PPO + Node features | -0.22 | -0.37 | -0.67 | 0.25 |
| PPO + Random GNN | -0.26 | -0.45 | -0.72 | 0.25 |
| PPO + GCN | -0.27 | -0.54 | -0.81 | 0.25 |
| PPO + GAT | -0.26 | -0.40 | -0.86 | 0.25 |

## Evaluation-time cost sensitivity (models trained at 10 bps)

| Variant | 0bps | 5bps | 10bps | 20bps | 40bps |
|---|---|---|---|---|---|
| PPO (returns only) | 1.12 | 0.94 | 0.76 | 0.41 | -0.29 |
| PPO + GAT | 1.13 | 1.01 | 0.89 | 0.65 | 0.17 |
| PPO + GAT (free-form) | 1.96 | 1.55 | 1.14 | 0.31 | -1.32 |
| PPO + GCN | 1.08 | 0.95 | 0.82 | 0.57 | 0.05 |
| PPO + Node features | 1.10 | 0.95 | 0.80 | 0.50 | -0.11 |
| PPO + Random GNN | 1.13 | 1.01 | 0.89 | 0.66 | 0.19 |

## GNN proxy task (rank IC of predicted vs. realised same-day returns, inputs dated t-1)

| Encoder | Val IC | Val t-stat | Test IC | Test t-stat |
|---|---|---|---|---|
| gcn | +0.0151 | +0.58 | +0.0087 | +0.59 |
| gat | +0.0136 | +0.46 | +0.0108 | +0.66 |
| random | +0.0116 | +0.44 | +0.0043 | +0.29 |
