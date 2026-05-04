# Loan Approval Prediction — Machine Learning Classification

Predicting mortgage loan approval using six machine learning classifiers on a dataset of 614 loan applications. The project covers the full pipeline from data cleaning and class imbalance handling to hyperparameter tuning and model interpretability with SHAP.

**Dataset:** [Loan Prediction Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) — 614 training samples, 367 test samples, 12 features

---

## Problem

Loan approval decisions involve evaluating multiple applicant attributes simultaneously. This project builds and compares classification models to predict whether a loan application will be approved (Y) or rejected (N), and identifies the most influential factors driving approval decisions.

**Class distribution:** 69% approved (Y), 31% rejected (N) — imbalanced dataset requiring special handling.

---

## Pipeline

### 1. Data Cleaning — Two Imputation Strategies Compared
Missing values were handled using two approaches and results compared:

- **Strategy 1:** Mode imputation for categoricals, median for numerics
- **Strategy 2:** KNN imputation (k=5) after label-encoding all categorical variables

KNN imputation preserves relationships between variables, making it more principled than simple mode/median replacement.

### 2. EDA Highlights
- **Credit history** is the strongest single predictor — applicants with credit history are dramatically more likely to be approved
- **Semiurban** property area shows the highest approval proportion
- Applicant income and loan amount are positively correlated, but income alone does not strongly distinguish approvals from rejections
- Lower total income (applicant + co-applicant) is associated with lower approval rates

### 3. Class Imbalance — SMOTE
The training set was balanced using **SMOTE (Synthetic Minority Over-sampling Technique)**, expanding the minority class (N) from 192 to 422 samples, matching the majority class.

### 4. Model Training — GridSearchCV with 5-Fold CV
Six models were trained with exhaustive hyperparameter search:

| Model | Best Parameters | Test Accuracy |
|---|---|---|
| **Logistic Regression** | C=1, penalty=l2, solver=liblinear | **87.01%** |
| Random Forest | n_estimators=100, max_depth=None | 85.83% |
| Gradient Boosting | learning_rate=0.2, n_estimators=50, max_depth=3 | 85.04% |
| Decision Tree | max_depth=10, min_samples_leaf=2 | 81.89% |
| KNN | k=5, metric=manhattan, weights=distance | 64.17% |
| Neural Network (MLP) | tanh, alpha=0.01, layers=(100,50) | 54.33% |

**Best model: Logistic Regression** (87.01% accuracy), outperforming all tree-based and neural network approaches on this dataset size.

### 5. Model Interpretability — SHAP
SHAP (SHapley Additive exPlanations) values were computed for the logistic regression model to explain individual predictions. Permutation importance was used for KNN and neural network models. **Credit history** consistently ranks as the top feature across all interpretability methods.

---

## Key Findings

- Credit history alone explains a large portion of the variance in loan approval
- Ensemble methods (Random Forest, GBM) perform comparably to logistic regression, suggesting the decision boundary is relatively linear
- KNN and neural networks underperform, likely due to the small dataset size and high-dimensional one-hot encoded feature space
- SMOTE effectively addresses class imbalance without distorting model performance

---

## Tech Stack

**Language:** Python

**Key libraries:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn` (SMOTE), `shap`, `xgboost`

**Methods:** KNN imputation, SMOTE, one-hot encoding, GridSearchCV (5-fold CV), logistic regression, KNN, decision tree, random forest, gradient boosting, MLP, SHAP interpretability, permutation importance
