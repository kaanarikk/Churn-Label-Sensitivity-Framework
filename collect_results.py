"""Collect all result numbers for paper revision."""
import pandas as pd
import os

d = 'results'

mr = pd.read_csv(os.path.join(d, 'model_results.csv'))
bal = mr[mr['Imbalance']=='balanced']
for split in ['S1_Random','S2_Temporal','S3_Temporal_Gap','S4_WalkForward']:
    print(f'\n=== {split} (balanced) ===')
    sub = bal[bal['Split']==split][['Model','AUC_ROC','F1','Precision','Recall','Accuracy','Brier']]
    print(sub.to_string(index=False))

print('\n=== Leakage Inflation ===')
li = pd.read_csv(os.path.join(d, 'leakage_inflation.csv'))
print(li.to_string(index=False))

print('\n=== SHAP Importance ===')
sh = pd.read_csv(os.path.join(d, 'shap_importance.csv'))
print(sh.to_string(index=False))

print('\n=== Calibration ===')
cal = pd.read_csv(os.path.join(d, 'calibration_results.csv'))
print(cal.to_string(index=False))

print('\n=== AUC CIs ===')
ci = pd.read_csv(os.path.join(d, 'auc_confidence_intervals.csv'))
print(ci.to_string(index=False))

print('\n=== DeLong Pairwise ===')
pw = pd.read_csv(os.path.join(d, 'delong_pairwise.csv'))
print(pw.to_string(index=False))

print('\n=== Ablation ===')
ab = pd.read_csv(os.path.join(d, 'ablation_study.csv'))
print(ab.to_string(index=False))

print('\n=== Leakage Comparison ===')
lc = pd.read_csv(os.path.join(d, 'leakage_comparison.csv'))
print(lc.to_string(index=False))

print('\n=== Clean Sensitivity ===')
cs = pd.read_csv(os.path.join(d, 'churn_sensitivity_clean.csv'))
print(cs.to_string(index=False))

print('\n=== Imbalance ===')
ic = pd.read_csv(os.path.join(d, 'imbalance_comparison.csv'))
print(ic.to_string(index=False))

print('\n=== S4 WalkForward std ===')
s4 = bal[bal['Split']=='S4_WalkForward'][['Model','AUC_ROC','AUC_ROC_std']]
print(s4.to_string(index=False))

# Also the diagnostic sensitivity
print('\n=== Diagnostic Sensitivity ===')
ds = pd.read_csv(os.path.join(d, 'churn_sensitivity.csv'))
print(ds.to_string(index=False))
