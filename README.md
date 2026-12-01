# ChurnPredict AI: Customer Churn Prediction System

Comparative analysis of machine learning models for predicting bank customer churn.

## Problem
Predict whether a bank customer will leave the bank (`Exited` = 1) from demographic and account information. This is binary classification on imbalanced data (about 20% churners).

## Dataset
- **Name:** Bank Customer Churn (`Churn_Modelling.csv`)
- **Source:** https://www.kaggle.com/datasets/adammaus/predicting-churn-for-bank-customers
- **Size:** 10,000 rows, 14 columns (10 input features, 1 target, 3 ID columns that are removed)

## How to run
1. Open `Code/ChurnPredict_AI.ipynb` in Google Colab.
2. Runtime → Run all. The dataset downloads automatically with `kagglehub`. If that fails, upload `Churn_Modelling.csv` when the cell asks.
3. All settings are in the CONFIG cell (Step 1). Full run time is about 5–10 minutes on Colab.

## Workflow
1. Data understanding (shape, data types, missing values, duplicates, statistics)
2. EDA (target imbalance, histograms, box plots/IQR outliers, churn rate by category, correlation heatmap)
3. Preprocessing: remove duplicates and IDs, feature engineering (`HasZeroBalance`, `BalanceSalaryRatio`), then imputation + StandardScaler + One-Hot Encoding inside a scikit-learn Pipeline, fitted on training data only (no leakage)
4. Stratified 70/30 train-test split (`random_state = 42`)
5. Baseline: DummyClassifier (most frequent)
6. Models: Logistic Regression, Decision Tree, Random Forest, KNN, SVM (RBF), Gradient Boosting, XGBoost
7. Class imbalance: stratification, `class_weight="balanced"` / `scale_pos_weight`, imbalance-aware metrics
8. Tuning: GridSearchCV / RandomizedSearchCV, 5-fold stratified CV, scored by F1
9. Evaluation: Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC, confusion matrices, ROC and PR curves
10. Interpretation: permutation importance, tree importances, logistic coefficients, optional SHAP, error analysis
11. Threshold analysis and a prediction demo (`predict_churn()`)

## Reproducibility
- Random seed: 42 everywhere
- Model parameters: printed in Step 12 and saved to `churn_outputs/tuning_best_parameters.csv`
- Results: saved to `churn_outputs/` (CSV tables, 16+ figures, trained model `.joblib`)
- Library versions: printed in Step 1

## Requirements
See `requirements.txt`.
