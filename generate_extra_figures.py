"""Generate additional figures for the CLSF paper."""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
import os

OUT = os.path.join("results", "figures")
os.makedirs(OUT, exist_ok=True)

# ---------- Style ----------
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

# ===================================================================
# Figure 1: Dual-protocol sensitivity (Diagnostic vs Clean AUC vs N)
# ===================================================================
diag = pd.read_csv("results/churn_sensitivity.csv")
clean = pd.read_csv("results/churn_sensitivity_clean.csv")

fig, ax1 = plt.subplots(figsize=(8, 5))

ns_diag = diag['N_days'].values
ns_clean = clean['N_days'].values

ax1.plot(ns_diag, diag['AUC_ROC'], 'o-', color='#e74c3c', linewidth=2.2,
         markersize=8, label='Diagnostic (S1, all features)', zorder=3)
ax1.plot(ns_clean, clean['AUC_ROC'], 's-', color='#2980b9', linewidth=2.2,
         markersize=8, label='Clean (S3, safe features)', zorder=3)

# fill area between to highlight gap
ns_common = sorted(set(ns_diag) & set(ns_clean))
diag_common = [diag.loc[diag['N_days'] == n, 'AUC_ROC'].values[0] for n in ns_common]
clean_common = [clean.loc[clean['N_days'] == n, 'AUC_ROC'].values[0] for n in ns_common]
ax1.fill_between(ns_common, clean_common, diag_common, alpha=0.15, color='gray',
                 label='Evaluation optimism gap')

ax1.set_xlabel('Inactivity Window N (days)')
ax1.set_ylabel('AUC-ROC')
ax1.set_title('Dual-Protocol Churn Sensitivity Analysis')
ax1.set_xticks(ns_diag)
ax1.set_ylim(0.45, 1.05)
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)
ax1.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5, label='_nolegend_')

# add churn rate annotations for clean protocol on secondary axis
ax2 = ax1.twinx()
ax2.bar(ns_clean, clean['churn_rate_pct'], width=1.2, alpha=0.15, color='#2980b9',
        label='Churn rate % (clean)')
ax2.set_ylabel('Churn Rate (%)', color='#2980b9')
ax2.tick_params(axis='y', labelcolor='#2980b9')
ax2.set_ylim(0, 100)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "dual_sensitivity.png"))
plt.close(fig)
print("[OK] dual_sensitivity.png")


# ===================================================================
# Figure 2: Leakage inflation — S1 vs S3 AUC per model (grouped bar)
# ===================================================================
mr = pd.read_csv("results/model_results.csv")
# Use balanced imbalance strategy for consistency
s1 = mr[(mr['Split'] == 'S1_Random') & (mr['Imbalance'] == 'balanced')].copy()
s3 = mr[(mr['Split'] == 'S3_Temporal_Gap') & (mr['Imbalance'] == 'balanced')].copy()
# only models in both
models = ['LogisticRegression', 'RandomForest', 'XGBoost', 'LightGBM', 'StackingEnsemble']
s1 = s1[s1['Model'].isin(models)].set_index('Model').loc[models]
s3 = s3[s3['Model'].isin(models)].set_index('Model').loc[models]

labels = ['LR', 'RF', 'XGB', 'LGBM', 'Stack']

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
bars1 = ax.bar(x - width/2, s1['AUC_ROC'].values, width, label='S1 Random',
               color='#e74c3c', edgecolor='white', linewidth=0.5)
bars2 = ax.bar(x + width/2, s3['AUC_ROC'].values, width, label='S3 Temporal + Gap',
               color='#2980b9', edgecolor='white', linewidth=0.5)

# annotate inflation
for i in range(len(labels)):
    diff = s1['AUC_ROC'].values[i] - s3['AUC_ROC'].values[i]
    mid_y = (s1['AUC_ROC'].values[i] + s3['AUC_ROC'].values[i]) / 2
    ax.annotate(f'{diff:+.3f}', xy=(x[i] + width/2 + 0.05, mid_y),
                fontsize=9, color='#c0392b', fontweight='bold',
                ha='left', va='center')

ax.set_xlabel('Model')
ax.set_ylabel('AUC-ROC')
ax.set_title('Split Strategy Leakage: S1 Random vs S3 Temporal + Gap')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0.65, 0.85)
ax.legend()
ax.grid(True, axis='y', alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(OUT, "leakage_inflation_bars.png"))
plt.close(fig)
print("[OK] leakage_inflation_bars.png")


# ===================================================================
# Figure 3: Model AUC with DeLong CI error bars (S3)
# ===================================================================
ci = pd.read_csv("results/auc_confidence_intervals.csv")
ci_s3 = ci[ci['Split'] == 'S3_Temporal_Gap'].copy()
ci_s3 = ci_s3.set_index('Model').loc[models]

labels_ci = ['LR', 'RF', 'XGB', 'LGBM', 'Stack']
aucs = ci_s3['AUC'].values
lo = aucs - ci_s3['CI_Lower'].values
hi = ci_s3['CI_Upper'].values - aucs

colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6', '#e74c3c']

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(np.arange(len(labels_ci)), aucs, xerr=[lo, hi],
        color=colors, edgecolor='white', linewidth=0.5,
        height=0.55, capsize=5, error_kw={'linewidth': 1.5, 'color': '#333'})

for i, (a, l, h) in enumerate(zip(aucs, ci_s3['CI_Lower'].values, ci_s3['CI_Upper'].values)):
    ax.text(a + 0.001, i, f'{a:.3f} [{l:.3f}, {h:.3f}]',
            va='center', fontsize=9, fontweight='bold')

ax.set_yticks(np.arange(len(labels_ci)))
ax.set_yticklabels(labels_ci)
ax.set_xlabel('AUC-ROC')
ax.set_title('Model Comparison with 95% DeLong CIs (S3 Temporal + Gap)')
ax.set_xlim(0.68, 0.76)
ax.grid(True, axis='x', alpha=0.3)
ax.invert_yaxis()

fig.tight_layout()
fig.savefig(os.path.join(OUT, "model_auc_ci.png"))
plt.close(fig)
print("[OK] model_auc_ci.png")


# ===================================================================
# Figure 4: Feature group ablation horizontal bar
# ===================================================================
abl = pd.read_csv("results/ablation_study.csv")

fig, ax = plt.subplots(figsize=(7, 3.5))
groups = abl['Feature_Group'].values
aucs_abl = abl['AUC_ROC'].values

colors_abl = ['#2ecc71', '#e67e22', '#3498db']
bars = ax.barh(range(len(groups)), aucs_abl, color=colors_abl, height=0.5,
               edgecolor='white', linewidth=0.5)

for i, (g, a) in enumerate(zip(groups, aucs_abl)):
    drop = abl['AUC_Drop'].values[i]
    label = f'AUC = {a:.3f}'
    if pd.notna(drop) and drop > 0:
        label += f'  (Δ = −{drop:.4f})'
    ax.text(a + 0.002, i, label, va='center', fontsize=10, fontweight='bold')

ax.set_yticks(range(len(groups)))
ax.set_yticklabels(groups)
ax.set_xlabel('AUC-ROC')
ax.set_title('Feature Group Ablation (LightGBM, S1 Random, balanced)')
ax.set_xlim(0.7, 0.84)
ax.grid(True, axis='x', alpha=0.3)
ax.invert_yaxis()

fig.tight_layout()
fig.savefig(os.path.join(OUT, "ablation_bars.png"))
plt.close(fig)
print("[OK] ablation_bars.png")


print("\n=== All extra figures generated ===")
