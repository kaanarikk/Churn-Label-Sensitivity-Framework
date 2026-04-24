# Churn Label Sensitivity Framework (CLSF)

This repository contains the implementation of the **Churn Label Sensitivity Framework (CLSF)**, a leakage-aware and temporally faithful pipeline for churn prediction in mobile gaming.

The framework investigates how inactivity-window selection, feature leakage, and validation strategy affect churn prediction performance. It evaluates multiple churn definitions, audits temporally invalid features, compares several machine learning models, and provides explainability, calibration, and business-impact analyses.

## Overview

CLSF consists of four main stages:

1. **Label Sensitivity Analysis**  
   Evaluates multiple inactivity windows \(N \in \{3,4,5,6,7,14,21,30\}\) and analyzes their effect on churn prevalence and model performance.

2. **Feature Leakage Audit**  
   Separates temporally valid features from leaked variables and quantifies the performance inflation caused by leakage.

3. **Multi-Strategy Evaluation**  
   Compares machine learning models under random, temporal, temporal-gap, and walk-forward validation strategies.

4. **Explainability and Business Impact**  
   Uses SHAP, calibration metrics, and revenue-at-risk analysis to interpret model behavior and estimate practical impact.

## Main Features

- Churn label sensitivity analysis across multiple inactivity windows
- Temporal feature leakage detection
- Random vs. temporal split comparison
- Evaluation of Logistic Regression, Random Forest, XGBoost, LightGBM, and Stacking models
- Class-imbalance handling with class weights and SMOTE
- SHAP-based explainability
- Calibration analysis using ECE, MCE, and Brier score
- Alternative baseline comparison with BG/NBD and LSTM
- Business impact and ROI estimation

## Repository Structure

```text
.
├── data/                 # Input datasets or processed data files
├── scripts/              # Main experiment scripts
├── results/              # Output tables, figures, and model results
├── figures/              # Generated visualizations
├── models/               # Saved models, if applicable
└── README.md
