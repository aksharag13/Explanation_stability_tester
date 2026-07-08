"""
main.py
-------
End-to-end pipeline for the Explanation Stability Tester.
Expects:
    data/S2/S2.pkl
    data/S3/S3.pkl
    ... (any WESAD subjects placed in data/)
"""
import os
import sys
import warnings
import numpy as np
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

from preprocessing.load_wesad  import load_all_subjects
from preprocessing.preprocess  import normalize_features, apply_scaler, create_windows
from model.lstm_model          import LSTMTrainer
from perturbation.perturb      import PERTURBATION_REGISTRY
from explainability.shap_explain import SHAPExplainer
from evaluation.metrics        import evaluate_stability
from visualization.plots       import (
    plot_training_history,
    plot_feature_importance,
    plot_temporal_heatmap,
    plot_stability_scores,
    plot_l2_distributions,
    plot_summary_dashboard,
)

DATA_DIR = 'data/WESAD'
RESULTS_DIR   = 'results'
PLOTS_DIR     = os.path.join(RESULTS_DIR, 'plots')
MODEL_PATH    = os.path.join(RESULTS_DIR, 'lstm_stress.pth')

WINDOW_SIZE   = 32       # timesteps per window  (32 × 0.25s = 8 seconds at 4Hz)
STEP_SIZE     = 8        # stride between windows
N_EXPLAIN     = 100      # number of test windows to explain (keep small for SHAP)
BG_SIZE       = 50       # background samples for GradientExplainer
EPOCHS        = 30
BATCH_SIZE    = 64
PATIENCE      = 7
LEARNING_RATE = 1e-3

os.makedirs(PLOTS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def banner(msg: str) -> None:
    print(f'\n{"=" * 60}')
    print(f'  {msg}')
    print(f'{"=" * 60}')

banner('STEP 1 | Loading WESAD Data')

X_raw, y_raw, feature_names = load_all_subjects(DATA_DIR)

print(f'\n  Total samples  : {len(X_raw)}')
print(f'  Features       : {feature_names}')
print(f'  Class counts   : {dict(zip(*np.unique(y_raw, return_counts=True)))}')
print(f'    (0=baseline, 1=stress, 2=amusement)')

banner('STEP 2 | Normalizing & Creating Windows')

X_norm, scaler = normalize_features(X_raw)

# Sliding window segmentation
X_windows, y_windows = create_windows(
    X_norm, y_raw,
    window_size=WINDOW_SIZE,
    step_size=STEP_SIZE
)

print(f'  Window shape   : {X_windows.shape}   (N, T, F)')
print(f'  Label shape    : {y_windows.shape}')
print(f'  Window classes : {dict(zip(*np.unique(y_windows, return_counts=True)))}')

banner('STEP 3 | Train / Val / Test Split')

X_tmp, X_test, y_tmp, y_test = train_test_split(
    X_windows, y_windows,
    test_size=0.15, stratify=y_windows, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp,
    test_size=0.18, stratify=y_tmp, random_state=42
)

print(f'  Train  : {X_train.shape}')
print(f'  Val    : {X_val.shape}')
print(f'  Test   : {X_test.shape}')
banner('STEP 4 | Training LSTM Classifier')

trainer = LSTMTrainer(
    input_size    = X_train.shape[2],   # number of features (5)
    hidden_size   = 64,
    num_layers    = 2,
    num_classes   = 3,
    learning_rate = LEARNING_RATE,
    dropout       = 0.3
)

trainer.train(
    X_train, y_train,
    X_val,   y_val,
    epochs     = EPOCHS,
    batch_size = BATCH_SIZE,
    patience   = PATIENCE
)
test_preds = trainer.predict(X_test)
test_acc   = (test_preds == y_test).mean()
print(f'\n  Test Accuracy : {test_acc:.4f}')

# Save model
trainer.save(MODEL_PATH)

# Save training curves
plot_training_history(
    trainer.history,
    save_path=os.path.join(PLOTS_DIR, 'training_history.png')
)

banner('STEP 5 | SHAP Explanations — Original Inputs')
rng = np.random.default_rng(42)
explain_idx = rng.choice(len(X_test), min(N_EXPLAIN, len(X_test)), replace=False)
X_explain   = X_test[explain_idx]

explainer = SHAPExplainer(
    model           = trainer.model,
    device          = trainer.device,
    background_size = BG_SIZE
)
explainer.fit(X_train)

print('  Computing SHAP values for original inputs...')
shap_orig      = explainer.explain(X_explain)           # (N, T, F)
feat_imp_orig  = explainer.feature_importance(shap_orig) # (N, F)
temp_imp_orig  = explainer.temporal_importance(shap_orig) # (N, T)

print(f'  SHAP array shape : {shap_orig.shape}')
print(f'  Feat imp shape   : {feat_imp_orig.shape}')

np.save(os.path.join(RESULTS_DIR, 'shap_original.npy'), shap_orig)

banner('STEP 6 | Perturbation → Explanation → Stability Evaluation')

results_by_type = {}

for pname, perturb_fn in PERTURBATION_REGISTRY.items():
    print(f'\n  ▶ Perturbation: {pname}')

    # Apply perturbation
    X_perturbed = perturb_fn(X_explain)

    # Generate SHAP explanations for perturbed input
    print(f'    Computing SHAP values...')
    shap_pert     = explainer.explain(X_perturbed)
    feat_imp_pert = explainer.feature_importance(shap_pert)
    temp_imp_pert = explainer.temporal_importance(shap_pert)

    # Save perturbed SHAP values
    np.save(
        os.path.join(RESULTS_DIR, f'shap_{pname.lower()}.npy'),
        shap_pert
    )

    # Evaluate stability
    res = evaluate_stability(
        orig_feat_imp = feat_imp_orig,
        pert_feat_imp = feat_imp_pert,
        orig_temp_imp = temp_imp_orig,
        pert_temp_imp = temp_imp_pert,
        top_k         = 3
    )
    results_by_type[pname] = res

    print(f'    Stability Score  : {res["stability_score"]:.4f}')
    print(f'    Spearman ρ       : {res["spearman_corr"]:.4f}')
    print(f'    L2 Mean ± Std    : {res["l2_mean"]:.4f} ± {res["l2_std"]:.4f}')
    print(f'    Relative L2      : {res["rel_l2_mean"]:.4f}')
    print(f'    Top-3 Overlap    : {res["top_k_overlap"]:.4f}')
    if 'temporal_spearman' in res:
        print(f'    Temporal ρ       : {res["temporal_spearman"]:.4f}')

    plot_feature_importance(
        orig_imp         = feat_imp_orig,
        pert_imp         = feat_imp_pert,
        feature_names    = feature_names,
        perturbation_name = pname,
        save_path        = os.path.join(PLOTS_DIR, f'feat_imp_{pname}.png')
    )

banner('STEP 7 | Temporal Importance Heatmap')

X_combined    = PERTURBATION_REGISTRY['Combined'](X_explain)
shap_combined = explainer.explain(X_combined)
temp_imp_comb = explainer.temporal_importance(shap_combined)

plot_temporal_heatmap(
    orig_temp = temp_imp_orig,
    pert_temp = temp_imp_comb,
    n_samples = 20,
    save_path = os.path.join(PLOTS_DIR, 'temporal_heatmap.png')
)

banner('STEP 8 | Aggregate Visualisations')

plot_stability_scores(
    results_by_type,
    save_path=os.path.join(PLOTS_DIR, 'stability_scores.png')
)

plot_l2_distributions(
    results_by_type,
    save_path=os.path.join(PLOTS_DIR, 'l2_distributions.png')
)

plot_summary_dashboard(
    results_by_type = results_by_type,
    feature_names   = feature_names,
    orig_feat_imp   = feat_imp_orig,
    save_path       = os.path.join(PLOTS_DIR, 'summary_dashboard.png')
)
banner('STEP 9 | Final Summary')

print(f'\n  Model Test Accuracy : {test_acc:.4f}')
print(f'  Features            : {feature_names}')
print(f'  Windows explained   : {len(X_explain)}')
print()
print(f'  {"Perturbation":<14} {"Score":>7} {"Spearman":>9} '
      f'{"L2 Mean":>9} {"Rel L2":>8} {"Top-3":>8}')
print(f'  {"-" * 58}')

for pname, res in results_by_type.items():
    print(f'  {pname:<14} '
          f'{res["stability_score"]:>7.4f} '
          f'{res["spearman_corr"]:>9.4f} '
          f'{res["l2_mean"]:>9.4f} '
          f'{res["rel_l2_mean"]:>8.4f} '
          f'{res["top_k_overlap"]:>8.4f}')

print(f'\n  All plots saved to  : {PLOTS_DIR}/')
print(f'  SHAP arrays saved to: {RESULTS_DIR}/')
print(f'  Model saved to      : {MODEL_PATH}')
import json
import csv
metrics_to_save = {}
for pname, res in results_by_type.items():
    metrics_to_save[pname] = {
        'stability_score': res['stability_score'],
        'spearman_corr':   res['spearman_corr'],
        'l2_mean':         res['l2_mean'],
        'l2_std':          res['l2_std'],
        'rel_l2_mean':     res['rel_l2_mean'],
        'rel_l2_std':      res['rel_l2_std'],
        'top_k_overlap':   res['top_k_overlap'],
        'temporal_spearman':    res.get('temporal_spearman', None),
        'temporal_l2_mean':     res.get('temporal_l2_mean', None),
        'temporal_rel_l2_mean': res.get('temporal_rel_l2_mean', None),
    }

json_path = os.path.join(RESULTS_DIR, 'stability_metrics.json')
with open(json_path, 'w') as f:
    json.dump(metrics_to_save, f, indent=2)
print(f'  Stability metrics saved → {json_path}')

csv_path = os.path.join(RESULTS_DIR, 'stability_metrics.csv')
csv_fields = ['perturbation', 'stability_score', 'spearman_corr',
              'l2_mean', 'l2_std', 'rel_l2_mean', 'rel_l2_std',
              'top_k_overlap', 'temporal_spearman']

with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=csv_fields)
    writer.writeheader()
    for pname, m in metrics_to_save.items():
        writer.writerow({
            'perturbation':    pname,
            'stability_score': m['stability_score'],
            'spearman_corr':   m['spearman_corr'],
            'l2_mean':         m['l2_mean'],
            'l2_std':          m['l2_std'],
            'rel_l2_mean':     m['rel_l2_mean'],
            'rel_l2_std':      m['rel_l2_std'],
            'top_k_overlap':   m['top_k_overlap'],
            'temporal_spearman': m.get('temporal_spearman', ''),
        })
print(f'  Stability metrics saved → {csv_path}')


history_path = os.path.join(RESULTS_DIR, 'training_history.csv')
with open(history_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_acc'])
    for i, (tl, vl, va) in enumerate(zip(
        trainer.history['train_loss'],
        trainer.history['val_loss'],
        trainer.history['val_acc']
    ), start=1):
        writer.writerow([i, tl, vl, va])
print(f'  Training history saved  → {history_path}')


config_path = os.path.join(RESULTS_DIR, 'experiment_config.json')
config = {
    'test_accuracy':  float(test_acc),
    'n_explained':    int(len(X_explain)),
    'window_size':    WINDOW_SIZE,
    'step_size':      STEP_SIZE,
    'epochs_run':     len(trainer.history['train_loss']),
    'batch_size':     BATCH_SIZE,
    'learning_rate':  LEARNING_RATE,
    'background_size': BG_SIZE,
    'feature_names':  feature_names,
    'n_train':        int(len(X_train)),
    'n_val':          int(len(X_val)),
    'n_test':         int(len(X_test)),
}
with open(config_path, 'w') as f:
    json.dump(config, f, indent=2)
print(f'  Experiment config saved → {config_path}')

np.save(os.path.join(RESULTS_DIR, 'feat_imp_original.npy'),  feat_imp_orig)
np.save(os.path.join(RESULTS_DIR, 'temp_imp_original.npy'),  temp_imp_orig)
print(f'  Feature/temporal importance arrays saved → {RESULTS_DIR}/')
print('\n  Done.\n')