# Experimental Reproducibility and Parameter Selection

## 1. Experimental Reproducibility

The reproduction experiments use the same code, data, parameters, and random seeds as the original
experiments.

- The DLinear results are fully reproducible.
- Models such as Autoformer are more sensitive to initialization and optimization and may exhibit
  larger reproduction discrepancies in individual experiments.
- Other deep learning models may show differences in the third decimal place, but the overall
  discrepancies are generally small.

These reproduction discrepancies do not affect the main experimental conclusions.

## 2. Parameter Selection

The parameters are selected in two stages.

### 2.1 Selecting A0

We first fix `m = 0`, meaning that the first-order term is excluded, and select candidate values of
`A0` based on the validation MSE. For each dataset-model pair, we select the `A0` that minimizes the
average validation MSE over the four prediction lengths (`96`, `192`, `336`, and `720`). The selected
`A0` is then shared across all four prediction lengths.

### 2.2 Selecting m

After determining `A0`, we keep it fixed and select `m` separately for each prediction length based
on the validation MSE. The actual coefficient of the first-order term is calculated as:

```text
A1 = A0 * m
```

### 2.3 Additional Notes

In principle, a broader joint search over `A0` and `m` may identify parameter combinations with
better performance. We use the constrained two-stage procedure to ensure a fair comparison with the
`m = 0` ablation setting. By keeping `A0` fixed after introducing the first-order term, the resulting
performance difference primarily reflects the effect of `m` and its corresponding first-order term,
rather than the effect of reselecting `A0`.

Using the validation MAE for parameter selection may also produce better results in some cases.
However, to maintain a consistent evaluation protocol across all experiments, we use the validation
MSE throughout the parameter selection process.

### 2.4 DBLoss Parameter Selection

DBLoss is also tuned rather than evaluated with a fixed arbitrary setting. For dataset-model settings
that overlap with the dbdos source code, we reuse the parameter values supplied by that implementation.
For settings without an overlap, we enumerate the DBLoss parameter search space and select the value
with the best validation MSE, following the same validation-based protocol as the Sobolev loss
parameters. The selected value is recorded in `DBLoss_Beta` in `result/combined_results.csv`.
