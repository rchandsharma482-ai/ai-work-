# AI Bankruptcy Early Warning — Model Evaluation

- Selected model: **HistGradientBoosting**
- Prediction horizon: **1 year**
- Decision threshold: **0.0900**
- Calibration: **Sigmoid calibration fitted on training data**

## Held-out test metrics

| Metric | Value |
|---|---:|
| selected_model | HistGradientBoosting |
| calibration | Sigmoid calibration fitted on training data |
| threshold_objective | f2 |
| decision_threshold | 0.09000000000000001 |
| accuracy | 0.9306530153577226 |
| balanced_accuracy | 0.7344104538185492 |
| precision | 0.167903852951573 |
| recall | 0.5289532293986637 |
| f1_score | 0.2548966997585189 |
| f2_score | 0.3698800809842704 |
| roc_auc | 0.8836560191745998 |
| pr_auc_average_precision | 0.20679578572411586 |
| brier_score | 0.01956702292958591 |
| test_rows | 40045 |
| test_positive_cases | 898 |
| test_positive_rate | 0.02242477213135223 |
| true_negatives | 36793 |
| false_positives | 2354 |
| false_negatives | 423 |
| true_positives | 475 |

## Confusion matrix

`[[TN, FP], [FN, TP]]`

`[[36793, 2354], [423, 475]]`

## Feature importance

| Feature | AP decrease mean | Standard deviation |
|---|---:|---:|
| Total_liabilities/total_assets | 0.168234 | 0.002219 |
| Net_profit/total_assets | 0.061961 | 0.003673 |
| EBIT/total_assets | 0.022994 | 0.001616 |
| EBIT/financial_costs | 0.010201 | 0.001357 |
| Net_profit/total_operating_revenue | 0.003103 | 0.001596 |
| Working_capital/total_assets | 0.001597 | 0.001088 |
| Current_assets/short_term_liabilities | 0.000435 | 0.000642 |

## Limitations

- One grouped holdout split; repeat across seeds for stability.
- Not a fully time-forward external validation study.
- Threshold is tuned on validation data and is not universal.
- Verify the `financial_costs` versus dashboard `Interest_Expense` mapping.
- Educational/research screening only; not a bankruptcy determination.
