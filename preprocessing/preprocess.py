"""
preprocess.py
-------------
Normalization and sliding-window segmentation.

Window label is determined by MAJORITY VOTE over all timesteps
in the window — not just the first sample.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler


def normalize_features(X: np.ndarray):
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def apply_scaler(X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.transform(X)


def create_windows(features: np.ndarray,
                   labels:   np.ndarray,
                   window_size: int = 32,
                   step_size:   int = 8):
    """
    Parameters
    ----------
    features    : np.ndarray  shape (T, F)   time × features
    labels      : np.ndarray  shape (T,)     integer class per timestep
    window_size : int   number of timesteps per window
    step_size   : int   stride between consecutive windows

    Returns
    -------
    X : np.ndarray  shape (N, window_size, F)
    y : np.ndarray  shape (N,)   majority-vote label per window
    """
    X_windows, y_windows = [], []
    T = len(features)

    for start in range(0, T - window_size + 1, step_size):
        end    = start + window_size
        window = features[start:end]                  # (window_size, F)
        w_labels = labels[start:end]

        # Majority vote: most frequent class in this window
        label = int(np.bincount(w_labels.astype(int)).argmax())

        X_windows.append(window)
        y_windows.append(label)

    X = np.array(X_windows, dtype=np.float32)   # (N, W, F)
    y = np.array(y_windows, dtype=np.int64)      # (N,)
    return X, y