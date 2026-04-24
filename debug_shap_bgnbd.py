"""Debug SHAP and BG/NBD issues."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from data_loader import load_transactions, load_playlog
from churn_labeling import compute_user_activity, create_churn_label
from feature_engineering import engineer_all_features

t = load_transactions()
p = load_playlog()
optimal_n = 14
reference_date = t['Date'].max()
cutoff_date = reference_date - pd.Timedelta(days=optimal_n)

features = engineer_all_features(t, p, cutoff_date)
user_activity = compute_user_activity(t, p)
labeled = create_churn_label(user_activity, optimal_n, reference_date)
dataset = features.merge(labeled[['UserID', 'churn', 'last_activity']], on='UserID', how='inner')
dataset['t_last_date_for_split'] = dataset['last_activity'].astype(np.int64)

exclude_cols = ['UserID', 'churn', 'last_activity', 't_last_date_for_split']
feature_cols = [c for c in dataset.columns if c not in exclude_cols]

# === DEBUG SHAP ===
print("=== DEBUG SHAP ===")
import lightgbm as lgb
import shap

X = dataset[feature_cols].values
y = dataset['churn'].values
X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)

sorted_idx = np.argsort(dataset['t_last_date_for_split'].values)
n = len(sorted_idx)
n_train = int(n * 0.65)
n_gap = int(n * 0.05)
train_idx = sorted_idx[:n_train]
test_idx = sorted_idx[n_train + n_gap:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"Train: {len(X_train)} ({y_train.mean():.3f} churn rate)")
print(f"Test:  {len(X_test)} ({y_test.mean():.3f} churn rate)")

model = lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
    num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
    class_weight='balanced')
model.fit(X_train, y_train)

from sklearn.metrics import roc_auc_score
y_prob = model.predict_proba(X_test)[:, 1]
print(f"Model AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"Model predict_proba range: [{y_prob.min():.4f}, {y_prob.max():.4f}]")

# Check feature importances from LightGBM directly
fi = model.feature_importances_
print(f"\nLGBM feature importances (sum={fi.sum()}):")
for f, i in sorted(zip(feature_cols, fi), key=lambda x: -x[1])[:5]:
    print(f"  {f}: {i}")

# SHAP with small sample for debug
X_small = X_test[:100]
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X_small)

print(f"\nSHAP type: {type(sv)}")
if isinstance(sv, list):
    print(f"  List len: {len(sv)}")
    for i, arr in enumerate(sv):
        print(f"  sv[{i}] shape: {arr.shape}, min: {arr.min():.6f}, max: {arr.max():.6f}, mean_abs: {np.abs(arr).mean():.6f}")
elif isinstance(sv, np.ndarray):
    print(f"  Shape: {sv.shape}, min: {sv.min():.6f}, max: {sv.max():.6f}, mean_abs: {np.abs(sv).mean():.6f}")
    if sv.ndim == 3:
        for c in range(sv.shape[2]):
            print(f"  class {c}: min={sv[:,:,c].min():.6f}, max={sv[:,:,c].max():.6f}, mean_abs={np.abs(sv[:,:,c]).mean():.6f}")

# Try shap.Explainer directly
print("\n--- Try shap.Explainer ---")
explainer2 = shap.Explainer(model)
explanation = explainer2(X_small)
print(f"Explanation.values shape: {explanation.values.shape}")
ev = explanation.values
if ev.ndim == 3:
    print(f"  class 0: mean_abs={np.abs(ev[:,:,0]).mean():.6f}")
    print(f"  class 1: mean_abs={np.abs(ev[:,:,1]).mean():.6f}")
else:
    print(f"  mean_abs={np.abs(ev).mean():.6f}")

# === DEBUG BG/NBD ===
print("\n\n=== DEBUG BG/NBD ===")
from alternative_baselines import prepare_rfm_for_bgnbd
rfm = prepare_rfm_for_bgnbd(t, cutoff_date)
print(f"RFM shape: {rfm.shape}")
print(f"frequency: min={rfm['frequency'].min()}, max={rfm['frequency'].max()}, mean={rfm['frequency'].mean():.2f}")
print(f"recency:   min={rfm['recency'].min()}, max={rfm['recency'].max()}, mean={rfm['recency'].mean():.2f}")
print(f"T:         min={rfm['T'].min()}, max={rfm['T'].max()}, mean={rfm['T'].mean():.2f}")
print(f"Pct with frequency=0: {(rfm['frequency']==0).mean():.2%}")
print(f"Pct with recency=0: {(rfm['recency']==0).mean():.2%}")
print(rfm.describe())
