# Where each table of the article comes from

| Article | File in `results/tables` |
|---|---|
| Table 2 | `../data_audit/elliptic_audit.csv`, `../data_audit/elliptic_per_step.csv` |
| Tables 5, 7, 8, 9 | `contrasts.csv` |
| Table 6, S5 | `added_comparisons.csv` (set "tree references") |
| Table 10, S12 | `overall.csv`, `fpr_budget.csv`, `alerts_pooled.csv` |
| Table S3 | `summary.csv` |
| Table S4 | `contrasts.csv` |
| Table S6 | `bootstrap_f1.csv` |
| Table S7 | `agreement_with_earlier_version.csv` |
| Table S9 | `per_step_summary.csv` |
| Table S11 | `pseudo_label_counts.csv` (read from the run log) |
| Table S13 | `added_comparisons.csv` (set "GraphSAGE and MLP") |

Table S8 reports an earlier version of the study and is not produced by this code.

## Codes

| Code | Meaning |
|---|---|
| `AF_noTS` | all 165 input columns |
| `CF_noTS` | 57 unflagged columns (f2-f22, f95-f130) |
| `CB_noTS` | the same 57 columns, backward links only |
| `NA_noTS` | 93 columns, address history (f23-f94) removed |
| `NF_noTS` | 129 columns, child transactions (f131-f166) removed |
| `rf`, `rf30`, `xgb`, `mlp`, `sage` | random forest, matched forest, XGBoost, perceptron, GraphSAGE |
| `gt_nossl`, `gt_ssl`, `gt_ssl_pl` | GT, GT-SSL, GT-SSL-PL |
| `I` | restricted pipeline, steps 1 to 34 only |
| `I+sc`, `I+ssl`, `I+lv`, `I+pl`, `I+lvpl` | one part opened to all steps: scaler, pre-training pool, communities, pseudo-label pool, the last two together |
| `T` | all parts opened |
