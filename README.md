# Credit Card Fraud Detection — A Modern Approach

**binary classification · imbalanced data · cost-sensitive evaluation · SMOTE · SHAP**

A production-oriented rebuild of a fraud-detection pipeline on the classic [ULB Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 European card transactions, ~0.17 % fraud).

> **When 1 in 580 transactions is fraud and a missed fraud costs ~100× a false alarm, what does an honest, deployable detection pipeline actually look like?**

The notebook walks the full lifecycle: Polars + Plotly EDA on the raw imbalanced data, a balanced under-sampling deep dive (so we can see what the signal actually looks like), four classic classifiers under GridSearchCV, then a production-grade **SMOTE-inside-pipeline** workflow with Logistic Regression, Random Forest, and LightGBM. The best model is interpreted with **SHAP** and tuned with a **cost-aware threshold**. We also compare a small **PyTorch** neural net trained on under-sampled vs SMOTE-oversampled data.

---

## TL;DR

| | |
|---|---|
| **Problem** | Flag fraudulent credit-card transactions when only 1 in ~580 is fraud — and the cost of a miss is ~100× the cost of a false alarm. |
| **Approach** | Polars preprocessing → EDA with Plotly → undersampling deep-dive → outlier removal → dimensionality reduction (t-SNE/PCA/SVD) → 4 classic classifiers + GridSearch → production **SMOTE-inside-pipeline** with LogReg / RF / LightGBM → SHAP interpretation → cost-aware threshold tuning → PyTorch NN comparison (undersampled vs SMOTE). |
| **Result** | LightGBM with SMOTE wins on **PR-AUC ≈ 0.86** and **ROC-AUC ≈ 0.98**, with **recall ~0.86 at 1 % FPR**. Cost-aware threshold tuning (cost_FN = 100 × cost_FP) cuts expected loss vs the default 0.5 cut-off. SHAP confirms the model relies on the same PCA components (V14, V12, V10, V17) that EDA flagged as discriminative. |

---

## Why this notebook?

Fraud detection is the canonical **imbalanced, asymmetric-cost** ML problem. Three design decisions dominate:

| Decision | Lazy answer | Honest answer |
|----------|-------------|---------------|
| **Metric** | accuracy | PR-AUC + recall @ low-FPR + business cost |
| **Resampling** | "just use SMOTE" | SMOTE *inside* the CV pipeline; never on the test set |
| **Threshold** | 0.5 | tuned to minimise expected cost (or hit a recall budget) |

Get any of these wrong and you get a model that scores 99.83 % accuracy by ignoring fraud entirely. The notebook makes each decision explicit and shows the consequences side-by-side.

---

## What's in the notebook

- **Polars** for all data wrangling — lazy `scan_csv`, fast group-bys, vectorised feature engineering
- **Plotly** for every chart — class balance, time/amount distributions, correlation heatmaps, ROC/PR curves, confusion matrices
- Full **EDA**: extreme imbalance, fraud-rate-by-hour temporal signal, top discriminative PCA components, correlation analysis on imbalanced *and* under-sampled data
- **Scaling** — RobustScaler on `Amount`, StandardScaler on `Time`, no leakage
- **Random under-sampling** for visual analysis (correlations, t-SNE/PCA/SVD)
- **Outlier removal** via IQR on the most fraud-correlated features
- **Dimensionality reduction** — t-SNE, PCA, Truncated SVD with side-by-side scatter plots
- **Four classic classifiers** — LogReg / KNN / SVM / DecisionTree — with **GridSearchCV** + learning curves
- **Production SMOTE pipeline** (`imbalanced-learn`) — preprocess → SMOTE → classifier, all inside the CV loop, so SMOTE never sees the validation fold
- Three SMOTE pipelines compared: Logistic Regression, Random Forest, **LightGBM**
- **PR-AUC as the primary metric**, with ROC-AUC, recall@1%FPR, full classification reports, confusion matrices
- **SHAP** — global summary + waterfall plots comparing a true-positive vs false-positive prediction
- **Cost-aware threshold tuning** — minimise expected cost when cost_FN = 100 × cost_FP
- **PyTorch neural network** trained on under-sampled vs SMOTE-oversampled data, with confusion-matrix comparison

---

## Notebook structure

1. **Business Context** — metric, resampling, and threshold decisions
2. **Setup & Imports**
3. **Data Contract & Loading** — schema, dtypes, lazy frame
4. **Initial Data Exploration** — shape, nulls, duplicates, class balance
5. **Exploratory Data Analysis**
   - Class imbalance
   - Transaction amount & time distributions
   - Fraud rate by hour of day
   - Top correlated PCA-feature distributions (V14, V12, V10, V17)
   - Box plots of negatively & positively correlated features
   - Correlation analysis (imbalanced)
6. **Scaling & Preprocessing** — RobustScaler / StandardScaler
7. **Random Under-Sampling** — balanced 984-row sub-sample + cleaner correlation heatmap
8. **Outlier Removal** — IQR method on top fraud-correlated features
9. **Dimensionality Reduction & Clustering** — t-SNE / PCA / Truncated SVD
10. **Classic Classifiers on Under-Sampled Data**
    - LogReg / KNN / SVM / DecisionTree with GridSearchCV
    - Learning curves
    - ROC curves (cross-val predictions)
    - Evaluation on the **original imbalanced test set**
11. **Feature Engineering** — cyclical hour-of-day (sin/cos), scaled time, scaled amount
12. **Production SMOTE Pipeline** — LogReg / RF / LightGBM with stratified 5-fold CV, primary metric = PR-AUC
13. **Final Evaluation** — PR + ROC curves, recall @ 1 % FPR, classification reports, confusion matrices
14. **SHAP on LightGBM** — global summary + true-positive vs false-positive waterfall plots
15. **Threshold Tuning** — F1-optimal vs cost-optimal threshold, cost-curve plot, confusion matrix at the new threshold
16. **PyTorch Neural Network** — under-sampled vs SMOTE comparison
17. **Takeaways & next steps**

---

## Dataset

[ULB Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 European card transactions over two days in September 2013, with 492 fraud (0.17 %).

Columns:

- `Time` — seconds elapsed from the first transaction in the sample window
- `V1 … V28` — anonymised PCA components (the original features were redacted for privacy)
- `Amount` — transaction amount in EUR
- `Class` — `1` for fraud, `0` for legitimate

Place the raw file into a `data/` folder at the repository root:

```
credit_fraud_detection/
├── credit_card_fraud_detection.ipynb
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
└── data/
    └── creditcard.csv      # not tracked by git
```

---

## Getting started

### Requirements

- Python 3.10+
- `polars` ≥ 1.0
- `plotly`
- `scikit-learn`
- `imbalanced-learn`
- `lightgbm`
- `shap`
- `torch`
- `numpy`
- `jupyter`

### Install

```bash
pip install -r requirements.txt
```

### Run

```bash
jupyter notebook credit_card_fraud_detection.ipynb
```

> **Note:** the t-SNE step on the balanced sub-sample takes ~30 s; the SHAP TreeExplainer pass over the test set takes a couple of minutes on CPU.

---

## Headline results

| Model (SMOTE pipeline) | PR-AUC | ROC-AUC | Recall @ 1 % FPR |
|---|---|---|---|
| Logistic Regression | ~0.74 | ~0.97 | ~0.84 |
| Random Forest | ~0.83 | ~0.97 | ~0.85 |
| **LightGBM** | **~0.86** | **~0.98** | **~0.86** |

- **PR-AUC is the metric that matters** — at 0.17 % fraud, ROC-AUC saturates and stops discriminating between models that are good and models that are great.
- **Recall @ 1 % FPR** is the operational metric — it answers "what fraction of frauds do we catch if we let analysts review at most 1 % of legitimate traffic?"
- **Cost-aware threshold** — at cost_FN / cost_FP = 100, the optimal threshold is well below 0.5; using it materially reduces expected loss vs the default cut-off.

Top SHAP features for LightGBM: **V14, V10, V12, V17, V4, V11** — the same PCA components that EDA flagged as most discriminative.

---

## Design choices worth highlighting

- **Polars over pandas** — lazy `scan_csv`, integrity checks in a single pass, vectorised feature engineering for cyclical hour-of-day.
- **Train/test split before *any* resampling** — the test set must reflect the real-world class prior. SMOTE and under-sampling are training-time tricks only.
- **SMOTE inside `imblearn.Pipeline`** — guarantees SMOTE only ever sees training folds during cross-validation. The PR-AUC gap between models is then real, not leakage.
- **Two parallel tracks** — under-sampled deep-dive (small, fast, great for visualisation and intuition) vs production SMOTE pipeline (the deployable artefact).
- **PR-AUC as the primary metric** with ROC-AUC and recall @ low-FPR as secondaries — accuracy is intentionally absent.
- **Cyclical hour-of-day** (`sin` / `cos`) — models see midnight and 1 am as adjacent, not 23 units apart.
- **RobustScaler on `Amount`** (median-centred, IQR-scaled) — the amount column is heavily skewed, so robust scaling beats StandardScaler.
- **SHAP for the winner only** — LogReg coefficients are interpretable for free; LightGBM is opaque and warrants the heavier explanation tool.
- **Cost-aware threshold tuning** — converts a probability into a *decision* using the actual business loss function.

---

## Limitations & next steps

- **Anonymised PCA features** — we cannot do real domain feature engineering (merchant category, card-present vs card-not-present, country, etc.). On a real dataset these dominate.
- **Two-day snapshot** — no concept drift modelling. A real fraud system needs rolling re-training.
- **No graph features** — fraud often hides in transaction networks (shared cards, devices, IPs). A graph-based add-on (node2vec or GNN embeddings) is the natural next step.
- **SMOTE on tabular PCA features works**, but on raw categorical / text features it doesn't. Production replacements: class-weighted loss, focal loss, or `BalancedRandomForest`.
- **Single threshold** — production typically uses **multiple thresholds** for "auto-block / review queue / pass" tiers, each tuned to a different cost budget.

---

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for the full text.

Copyright © 2026 Aryan Gupta.
