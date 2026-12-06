# Metric-Adaptive Tabular AutoML

A leak-free, metadata-driven binary classification framework that automatically adapts preprocessing, cross-validation, multi-family logit stacking, probability calibration, and cost-sensitive thresholding across distinct evaluation objectives (`roc_auc`, `log_loss`, and `decision_cost`).

## Highlights

* **Zero Data Leakage:** All schema inference, category vocabularies, smoothed out-of-fold (OOF) target encoding ($m = 20$ for categoricals with $>12$ levels), quantile/spline transforms, and early stopping run strictly inside each training fold.
* **Multi-Family Diversity:** Compares 9 regularized candidates across 4 model families on a shared 5-fold stratified split:
  * **LightGBM:** leaf-wise shallow-to-medium configs (`num_leaves` $\in \{4, 7, 15\}$) + randomized splits (`extra_trees=True`)
  * **XGBoost:** histogram depth-wise configs (`max_depth` $\in \{2, 4\}$) with native categorical support
  * **CatBoost:** symmetric trees (`depth` $\in \{4, 6\}$) with capped CTR complexity and Bernoulli subsampling
  * **Spline Logistic Regression (`lr_spline`):** median imputation with missing indicators, uniform quantile scaling, 5-knot cubic splines, and L2 regularization tuned over $C \in \{0.1, 1, 10, 50, 200\}$
* **Joint Stacking & Platt Calibration:** Ranks the top 2 models per family and selects the final subset via $3 \times 5$ repeated nested cross-validation over a non-negative L2-regularized logit stack ($\sigma(b + Zw),\ w \ge 0$), simultaneously calibrating probabilities. For `log_loss` tasks ($n \ge 2000$), post-hoc isotonic regression is enabled only if nested CV confirms a $>5 \times 10^{-4}$ improvement.
* **Cost-Aware Thresholding:** For asymmetric decision-cost tasks ($C = c_{\text{FP}}\,\text{FP} + c_{\text{FN}}\,\text{FN}$), trains on proper binary log loss without distorting class priors via oversampling, sweeps all unique nested-CV OOF cutoffs in $O(n \log n)$, and hedges 50/50 with the Bayes-optimal threshold $c_{\text{FP}} / (c_{\text{FP}} + c_{\text{FN}})$.
* **Multi-Seed Full-Data Refit:** Retrains selected members on 100% of development rows (4 seeds for LightGBM/XGBoost, 2 for CatBoost, 1 for `lr_spline`) and averages predictions in logit space.

## Pipeline Flow

1. **Schema Cleaning:** Drops identifier/target columns, maps infinities to `NaN`, assigns unseen or missing categoricals to `__MISSING__`, and appends a row-wise `__n_missing__` count.
2. **Fold-Internal Feature Encoding:** Preserves native `NaN` and categorical splits for GBDTs, adds inner OOF smoothed target encoding for high-cardinality categoricals ($>12$ levels), and builds a cubic-spline view for `lr_spline`.
3. **Metric-Aware Model Selection:** Trains all 9 candidates with early stopping on validation ROC-AUC (ranking tasks) or binary log loss (probabilistic and cost-sensitive tasks).
4. **Nested-CV Logit Stacking & Calibration:** Evaluates candidate subsets via $3 \times 5$ repeated nested CV, prunes models below 3% weight share, and fits final Platt-calibrated weights.
5. **Thresholding & Multi-Seed Serving:** Computes the Bayes-hedged cutoff for `decision_cost` objectives and refits selected models across seeds for fast inference.

## Benchmark Results

Evaluated across three tabular binary classification benchmarks (10k–15k rows, varying class imbalance and objectives). Total local training time across all three tasks is ~129 s, with 3.2–4.0 s test-set inference per task.

| Problem | Rows | Pos. Rate | Objective | 5-Fold OOF | Local 80/20 Holdout | Test Set | Inference Time |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **P1 Manufacturing** | 10,000 | 30.5% | ROC-AUC (↑) | `0.8538` | `0.8509` | **`0.8602`** | `4.0 s` |
| **P2 SME Credit** | 12,000 | 27.0% | Log Loss (↓) | `0.5127` | `0.4992` | **`0.5044`** | `3.2 s` |
| **P3 Telecom Faults** | 15,000 | 6.0% | Cost $FP + 10FN$ (↓) | `0.1983` (LL) | `0.6989` | **`0.6626`** (`t=0.0998`) | `3.2 s` |

## Diagnostics & Verification

`test.py` provides a standalone audit suite run on a 75/25 split with injected synthetic noise columns (`__noise_num1__`, `__noise_num2__`, `__noise_cat__`):

* **Univariate Leakage Screen:** Flags high univariate AUC or near-unique ID-like columns on training data only.
* **Overfit & Calibration Check:** Tracks train-vs-holdout AUC/LogLoss gaps, mean predicted probability vs. true positive rate, Brier score, and model vs. Bayes vs. oracle cost thresholds.
* **Label-Shuffle Sanity Check:** Confirms holdout AUC collapses to ~0.50 under permuted training labels.
* **Permutation Importance & Learning Curves:** Measures holdout AUC drop and log-loss rise against synthetic noise baselines.

## Quick Start

### Python API

```python
from solution import StudentSolution

metadata = {
    "objective": "decision_cost",  # "roc_auc", "log_loss", or "decision_cost"
    "id_columns": ["record_id"],
    "cost_false_positive": 1.0,
    "cost_false_negative": 10.0,
}

model = StudentSolution(seed=47, n_splits=5, threads=4)
model.fit(X_train, y_train, metadata)

probs = model.predict_proba(X_test)
threshold = model.get_threshold()
preds = (probs >= threshold).astype(int)
