import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import Dict, List, Optional

sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)
PALETTE = sns.color_palette('Set2', 8)



def _reduce_to_1d(arr):
    """Convert (F, C) → (F,) safely"""
    if arr.ndim > 1:
        return arr.mean(axis=-1)
    return arr


def _save_or_show(fig: plt.Figure, save_path: Optional[str]) -> None:
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'  Plot saved → {save_path}')
    else:
        plt.show()
    plt.close(fig)



def plot_training_history(history: Dict, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history['train_loss'], label='Train', color=PALETTE[0])
    axes[0].plot(history['val_loss'], label='Val', color=PALETTE[1])
    axes[0].legend()
    axes[0].set_title("Loss")

    axes[1].plot(history['val_acc'], color=PALETTE[2])
    axes[1].set_title("Val Accuracy")

    plt.tight_layout()
    _save_or_show(fig, save_path)



def plot_feature_importance(orig_imp, pert_imp, feature_names,
                            perturbation_name='Perturbed', save_path=None):

    orig_mean = _reduce_to_1d(orig_imp.mean(axis=0))
    pert_mean = _reduce_to_1d(pert_imp.mean(axis=0))

    x = np.arange(len(feature_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, orig_mean, width, label='Original', color=PALETTE[0])
    ax.bar(x + width/2, pert_mean, width, label=perturbation_name, color=PALETTE[1])

    ax.set_xticks(x)
    ax.set_xticklabels(feature_names)
    ax.set_title("Feature Importance")
    ax.legend()

    plt.tight_layout()
    _save_or_show(fig, save_path)



def plot_temporal_heatmap(orig_temp, pert_temp, n_samples=20, save_path=None):

    orig_sub = orig_temp[:n_samples]
    pert_sub = pert_temp[:n_samples]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(orig_sub, aspect='auto')
    axes[0].set_title("Original")

    axes[1].imshow(pert_sub, aspect='auto')
    axes[1].set_title("Perturbed")

    plt.tight_layout()
    _save_or_show(fig, save_path)



def plot_stability_scores(results_by_type, save_path=None):

    types = list(results_by_type.keys())
    scores = [results_by_type[t]['stability_score'] for t in types]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(types, scores, color=PALETTE[:len(types)])
    ax.set_title("Stability Scores")

    plt.tight_layout()
    _save_or_show(fig, save_path)



def plot_l2_distributions(results_by_type, save_path=None):

    types = list(results_by_type.keys())

    data_l2 = [np.array(results_by_type[t]['l2_per_sample']).flatten() for t in types]
    data_rel = [np.array(results_by_type[t]['rel_l2_per_sample']).flatten() for t in types]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].boxplot(data_l2, labels=types)
    axes[0].set_title("L2")

    axes[1].boxplot(data_rel, labels=types)
    axes[1].set_title("Relative L2")

    plt.tight_layout()
    _save_or_show(fig, save_path)



def plot_summary_dashboard(results_by_type,
                           feature_names,
                           orig_feat_imp,
                           save_path=None):

    fig = plt.figure(figsize=(14, 5))
    gs = gridspec.GridSpec(1, 2)

    # Stability
    ax1 = fig.add_subplot(gs[0, 0])
    types = list(results_by_type.keys())
    scores = [results_by_type[t]['stability_score'] for t in types]
    ax1.barh(types, scores, color=PALETTE[:len(types)])
    ax1.set_title("Stability")

    # Feature importance
    ax2 = fig.add_subplot(gs[0, 1])
    mean_imp = _reduce_to_1d(orig_feat_imp.mean(axis=0))
    ax2.bar(feature_names, mean_imp, color=PALETTE[2])

    ax2.set_title("Feature Importance")

    plt.tight_layout()
    _save_or_show(fig, save_path)