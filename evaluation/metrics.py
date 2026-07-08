"""
metrics.py
----------
Stability metrics comparing explanations from original vs perturbed inputs.

All functions accept:
  orig : (N, F) or (N, T)  — explanations for original inputs
  pert : (N, F) or (N, T)  — explanations for perturbed inputs

The composite stability_score combines:
  - Spearman rank correlation  (higher = more stable ranking)
  - Relative L2 distance       (lower = smaller magnitude change)
  - Top-K feature overlap      (higher = same important features)
into a single score in [0, 1].
"""

import numpy as np
from scipy.stats import spearmanr
from typing import Dict, Optional

def spearman_correlation(orig: np.ndarray,
                         pert: np.ndarray) -> float:
    correlations = []

    for i in range(len(orig)):
        corr = spearmanr(orig[i].flatten(), pert[i].flatten()).correlation

        # Fix: handle array or NaN safely
        if corr is None:
            continue

        if isinstance(corr, np.ndarray):
            corr = np.mean(corr)

        if not np.isnan(corr):
            correlations.append(corr)

    return float(np.mean(correlations)) if correlations else 0.0


def l2_distance_per_sample(orig: np.ndarray,
                            pert: np.ndarray) -> np.ndarray:
    return np.linalg.norm(orig - pert, axis=1)   # (N,)


def relative_l2_per_sample(orig: np.ndarray,
                             pert: np.ndarray,
                             eps: float = 1e-8) -> np.ndarray:

    numerator   = l2_distance_per_sample(orig, pert)
    denominator = np.linalg.norm(orig, axis=1) + eps
    return numerator / denominator                # (N,)

def top_k_overlap(orig: np.ndarray,
                  pert: np.ndarray,
                  k: int = 3) -> float:
    """
    Handles multi-class SHAP outputs by averaging across classes.
    """
    overlaps = []

    for i in range(len(orig)):
        # Convert (F, C) → (F,) by averaging across classes
        orig_imp = orig[i].mean(axis=-1)
        pert_imp = pert[i].mean(axis=-1)

        top_orig = set(np.argsort(orig_imp)[-k:])
        top_pert = set(np.argsort(pert_imp)[-k:])

        overlap = len(top_orig & top_pert) / k
        overlaps.append(overlap)

    return float(np.mean(overlaps))

def stability_score(spearman:    float,
                    rel_l2_mean: float,
                    topk:        float,
                    w_spearman:  float = 0.5,
                    w_l2:        float = 0.3,
                    w_topk:      float = 0.2) -> float:
    """
    Composite explanation stability score in [0, 1].

    Each metric is normalised to [0, 1] before weighting:
      - Spearman  : (rho + 1) / 2           maps [-1,1] → [0,1]
      - Rel L2    : exp(-rel_l2_mean)        maps [0,∞) → (0,1]
      - Top-K     : already in [0,1]

    Parameters
    ----------
    spearman    : mean Spearman correlation
    rel_l2_mean : mean relative L2 distance
    topk        : mean top-K overlap fraction
    w_*         : weights (must sum to 1.0)

    Returns
    -------
    score : float in [0, 1]
    """
    spearman_norm = (spearman + 1.0) / 2.0        # [-1,1] → [0,1]
    l2_norm       = float(np.exp(-rel_l2_mean))   # [0,∞) → (0,1]
    # topk is already [0,1]

    score = (w_spearman * spearman_norm
             + w_l2     * l2_norm
             + w_topk   * topk)
    return float(np.clip(score, 0.0, 1.0))


# ── Full Evaluation ──────────────────────────────────────────────────────────

def evaluate_stability(orig_feat_imp:  np.ndarray,
                        pert_feat_imp: np.ndarray,
                        orig_temp_imp: Optional[np.ndarray] = None,
                        pert_temp_imp: Optional[np.ndarray] = None,
                        top_k: int = 3) -> Dict:

    # Feature-level metrics
    spearman  = spearman_correlation(orig_feat_imp, pert_feat_imp)
    l2_arr    = l2_distance_per_sample(orig_feat_imp, pert_feat_imp)
    rel_l2_arr = relative_l2_per_sample(orig_feat_imp, pert_feat_imp)
    topk      = top_k_overlap(orig_feat_imp, pert_feat_imp, k=top_k)

    score = stability_score(
        spearman    = spearman,
        rel_l2_mean = float(rel_l2_arr.mean()),
        topk        = topk
    )

    result = {
        'stability_score': score,
        'spearman_corr':   spearman,
        'l2_mean':         float(l2_arr.mean()),
        'l2_std':          float(l2_arr.std()),
        'rel_l2_mean':     float(rel_l2_arr.mean()),
        'rel_l2_std':      float(rel_l2_arr.std()),
        'top_k_overlap':   topk,
        # Per-sample arrays kept for plotting
        'l2_per_sample':   l2_arr,
        'rel_l2_per_sample': rel_l2_arr,
    }

    # Optional temporal metrics
    if orig_temp_imp is not None and pert_temp_imp is not None:
        t_spearman   = spearman_correlation(orig_temp_imp, pert_temp_imp)
        t_l2_arr     = l2_distance_per_sample(orig_temp_imp, pert_temp_imp)
        t_rel_l2_arr = relative_l2_per_sample(orig_temp_imp, pert_temp_imp)

        result['temporal_spearman']       = t_spearman
        result['temporal_l2_mean']        = float(t_l2_arr.mean())
        result['temporal_rel_l2_mean']    = float(t_rel_l2_arr.mean())
        result['temporal_l2_per_sample']  = t_l2_arr

    return result