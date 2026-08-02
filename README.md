# 🍷 Predicting Wine Quality Using Machine Learning

A machine learning pipeline that classifies Portuguese Vinho Verde wine as "Good" or "Not Good" based solely on its chemical composition, comparing four classification models and addressing class imbalance with SMOTE.

**Group 12:** Bhoomi Manish Oza, Rebeca Korman, Sevgi Cosan Senbaslar, Vrinda Mathur, Shreya Goel

## Overview

Wine quality assessment is traditionally done by human expert panels through sensory evaluation, a process that's inherently subjective and inconsistent. This project builds a data-driven alternative: a binary classifier that predicts whether a wine will be rated "Good" (quality score >= 7) purely from its measurable chemical properties.

## Dataset

- **Source:** [UCI Wine Quality Dataset](https://archive.ics.uci.edu/ml/datasets/Wine+Quality)
- Two datasets (red and white Vinho Verde wine) combined into a single dataframe with a `type` indicator column
- ~20% of wines are labeled "Good" (quality >= 7), a meaningful class imbalance, which is why **AUC-ROC** was used as the primary evaluation metric rather than accuracy

## Feature Engineering

- `sulphur_ratio`: free SO2 / total SO2, capturing how much sulphur is "active" vs. bound
- `total_acidity`: fixed acidity + volatile acidity
- `body_index`: alcohol x residual sugar

## Handling Class Imbalance

Applied **SMOTE (Synthetic Minority Oversampling Technique)** to the training set only, generating synthetic examples of the minority "Good" class to give models a more balanced view during training.

## Models Trained

Four models were tuned via 10-fold cross-validation with `GridSearchCV`, optimizing for AUC-ROC:

| Model | Test AUC |
|---|---|
| **XGBoost** | **0.9006** |
| Gradient Boosting | 0.8830 |
| Decision Tree | 0.8152 |
| Logistic Regression | 0.8043 |

XGBoost was trained two ways: using `scale_pos_weight` on the original imbalanced data, and separately on SMOTE-resampled data, with the better-performing approach (`scale_pos_weight`, AUC 0.9006) kept as the final model.

## Key Insights

- **Alcohol content** was the strongest predictor of quality: higher alcohol wines tend to score better
- **Volatile acidity** was negatively associated with quality, consistent with a stronger "vinegar" character lowering ratings
- **Ensemble methods** (XGBoost, Gradient Boosting) meaningfully outperformed simpler models (Logistic Regression, Decision Tree), indicating wine quality depends on non-linear feature interactions
- **Wine type** (red vs. white) also contributed meaningfully to predictions

## Limitations

- Quality labels are inherently subjective, assigned by human expert panels; different experts may rate the same wine differently

## Tech Stack

- **Python**: pandas, numpy
- **Scikit-learn**: Logistic Regression, Decision Tree, Gradient Boosting, GridSearchCV, StandardScaler
- **XGBoost**
- **imbalanced-learn**: SMOTE
- **Matplotlib / Seaborn**: visualization
- **Google Colab**: development environment

## Setup

```bash
# Clone the repository
git clone <repository-url>
cd wine-quality-prediction

# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn

# Run the notebook
jupyter notebook Group_12_ML_Project.ipynb
```

**Note:** the notebook was developed in Google Colab and mounts Google Drive to load the dataset CSVs (`winequality-red.csv`, `winequality-white.csv`). To run locally, either remove the Drive-mount cell and place both CSVs in the working directory, or adjust the file paths.

## Reproducibility

All random processes use `random_state=42` for consistent results across runs.
