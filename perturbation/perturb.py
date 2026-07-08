"""
perturb.py
----------
Three perturbation strategies that simulate realistic wearable sensor noise.
All functions operate on windowed tensors: shape (N, T, F).
All return the same shape (N, T, F) as float32.
"""
import numpy as np
def gaussian_noise(X: np.ndarray,
                   noise_std: float = 0.05,
                   seed: int = 0) -> np.ndarray:
    rng    = np.random.default_rng(seed)
    X_out  = X.copy()

    for f in range(X.shape[2]):
        feat_std = X[:, :, f].std() + 1e-8
        noise    = rng.normal(
            loc   = 0.0,
            scale = noise_std * feat_std,
            size  = X[:, :, f].shape
        )
        X_out[:, :, f] += noise

    return X_out.astype(np.float32)


def temporal_jitter(X: np.ndarray,
                    max_shift: int = 2,
                    seed: int = 1) -> np.ndarray:
    rng   = np.random.default_rng(seed)
    X_out = X.copy()

    for i in range(X.shape[0]):
        shift = int(rng.integers(-max_shift, max_shift + 1))
        # np.roll wraps values around (circular shift along time axis)
        X_out[i] = np.roll(X[i], shift=shift, axis=0)

    return X_out.astype(np.float32)

def signal_dropout(X: np.ndarray,
                   dropout_prob: float = 0.05,
                   seed: int = 2) -> np.ndarray:
    rng  = np.random.default_rng(seed)
    mask = rng.random(X.shape) > dropout_prob      # True = keep, False = zero
    return (X * mask).astype(np.float32)

def combined_perturbation(X: np.ndarray,
                          noise_std:    float = 0.05,
                          max_shift:    int   = 2,
                          dropout_prob: float = 0.05,
                          seed: int = 3) -> np.ndarray:
    X_out = gaussian_noise(X,    noise_std=noise_std,       seed=seed)
    X_out = temporal_jitter(X_out, max_shift=max_shift,     seed=seed + 1)
    X_out = signal_dropout(X_out,  dropout_prob=dropout_prob, seed=seed + 2)
    return X_out

PERTURBATION_REGISTRY = {
    'Gaussian': gaussian_noise,
    'Jitter':   temporal_jitter,
    'Dropout':  signal_dropout,
    'Combined': combined_perturbation,
}