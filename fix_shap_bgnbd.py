"""Quick fix script to re-run SHAP and BG/NBD with corrected code."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
import pandas as pd
import numpy as np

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
print(f"Dataset: {len(dataset)} users, {len(feature_cols)} features")

# === SHAP Analysis (S3 Temporal-Gap) ===
print("\n=== SHAP Analysis (S3 Temporal-Gap) ===")
import lightgbm as lgb
import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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

model = lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
    num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
    class_weight='balanced')
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X_test)
print(f"SHAP values type: {type(sv)}")
if isinstance(sv, list):
    print(f"  List of {len(sv)} arrays, shape: {sv[0].shape}")
    sv = sv[1]  # Class 1 (churn)
elif isinstance(sv, np.ndarray):
    print(f"  ndarray shape: {sv.shape}")
    if sv.ndim == 3:
        sv = sv[:, :, 1]

mean_abs = np.abs(sv).mean(axis=0)
imp = pd.DataFrame({'Feature': feature_cols, 'Mean_SHAP': mean_abs}).sort_values('Mean_SHAP', ascending=False)
print(imp.head(10).to_string(index=False))
imp.to_csv('results/shap_importance.csv', index=False)

# Re-generate SHAP plots
os.makedirs('results/figures', exist_ok=True)

plt.figure(figsize=(12, 8))
shap.summary_plot(sv, X_test, feature_names=feature_cols, show=False, max_display=15)
plt.tight_layout()
plt.savefig('results/figures/shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()

plt.figure(figsize=(10, 6))
shap.summary_plot(sv, X_test, feature_names=feature_cols, plot_type='bar', show=False, max_display=15)
plt.tight_layout()
plt.savefig('results/figures/shap_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# Dependence plots for top 3
for feat in imp.head(3)['Feature'].tolist():
    idx = list(feature_cols).index(feat)
    plt.figure(figsize=(8, 5))
    shap.dependence_plot(idx, sv, X_test, feature_names=feature_cols, show=False)
    plt.tight_layout()
    safe_name = feat.replace('/', '_').replace(' ', '_')
    plt.savefig(f'results/figures/shap_dep_{safe_name}.png', dpi=300, bbox_inches='tight')
    plt.close()

print("\nSHAP plots saved.")

# === BG/NBD Baseline ===
print("\n=== BG/NBD Baseline ===")
from alternative_baselines import run_bgnbd_baseline
churn_labels = dataset[['UserID', 'churn']].copy()
try:
    bgnbd = run_bgnbd_baseline(t, cutoff_date, reference_date, optimal_n, churn_labels)
    if bgnbd:
        print(f"BG/NBD: AUC={bgnbd['AUC_ROC']}, F1={bgnbd['F1']}, Brier={bgnbd['Brier']}")
        # Update alternative_baselines.csv
        try:
            alt = pd.read_csv('results/alternative_baselines.csv')
        except:
            alt = pd.DataFrame()
        bgnbd_df = pd.DataFrame([bgnbd])
        alt = pd.concat([bgnbd_df, alt], ignore_index=True)
        alt.to_csv('results/alternative_baselines.csv', index=False)
    else:
        print("BG/NBD returned None")
except Exception as e:
    print(f"BG/NBD failed: {e}")

print("\nDone!")
