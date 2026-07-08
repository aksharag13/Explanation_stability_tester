"""
shap_explain.py
---------------
SHAP-based explanations for StressLSTM using GradientExplainer.
"""

import numpy as np
import torch
import shap


class SHAPExplainer:

    def __init__(self,
                 model,
                 device: str = 'cpu',
                 background_size: int = 50):
        self.model           = model
        self.device          = device
        self.background_size = background_size
        self.explainer       = None

    def fit(self, X_background: np.ndarray) -> None:
        self.model.train()

        n = min(self.background_size, len(X_background))
        idx = np.random.choice(len(X_background), n, replace=False)
        bg  = torch.FloatTensor(X_background[idx]).to(self.device)
        bg.requires_grad_(True)

        self.explainer = shap.GradientExplainer(self.model, bg)

    def explain(self, X: np.ndarray,
                batch_size: int = 32) -> np.ndarray:
        if self.explainer is None:
            raise RuntimeError('Call .fit() before .explain()')

        # Keep model in train mode so gradients are tracked
        self.model.train()
        all_shap = []

        for start in range(0, len(X), batch_size):
            batch = torch.FloatTensor(
                X[start: start + batch_size]
            ).to(self.device)
            batch.requires_grad_(True)
            shap_vals = self.explainer.shap_values(batch)

            if isinstance(shap_vals, list):
                stacked = np.stack([np.abs(sv) for sv in shap_vals], axis=0)
                avg     = stacked.mean(axis=0)          # (batch, T, F)
            else:
                avg = np.abs(shap_vals)

            all_shap.append(avg)

        self.model.eval()
        return np.vstack(all_shap)   # (N, T, F)

    def feature_importance(self, shap_values: np.ndarray) -> np.ndarray:
        return shap_values.mean(axis=1)   # (N, F)

    def temporal_importance(self, shap_values: np.ndarray) -> np.ndarray:
        return shap_values.mean(axis=2)   # (N, T)