"""
load_wesad.py
-------------
Loads real WESAD .pkl files for each subject.

WESAD signal sampling rates (wrist device):
  EDA  → 4 Hz
  BVP  → 64 Hz
  TEMP → 4 Hz
  Labels → 700 Hz (chest), but wrist labels are matched differently.
           We resample everything to 4 Hz (EDA/TEMP native rate).

Labels used:
  0 = not defined  ← EXCLUDED
  1 = baseline
  2 = stress
  3 = amusement
  4 = meditation   ← EXCLUDED (not all subjects have it)

We keep only labels 1, 2, 3 and remap:
  1 → 0 (baseline)
  2 → 1 (stress)
  3 → 2 (amusement)
"""

import os
import pickle
import numpy as np


# Sampling rates of raw WESAD wrist signals
FS_EDA   = 4    # Hz
FS_BVP   = 64   # Hz
FS_TEMP  = 4    # Hz
FS_LABEL = 700  # Hz  (chest-device label rate in WESAD)
TARGET_FS = 4   # Hz  (everything resampled to this)


def _resample_to_target(signal: np.ndarray,
                         orig_fs: int,
                         target_fs: int) -> np.ndarray:
    """
    Simple linear interpolation resampling.
    Works on 1-D arrays only.
    """
    if orig_fs == target_fs:
        return signal.flatten()

    n_orig   = len(signal)
    duration = n_orig / orig_fs                    # seconds
    t_orig   = np.linspace(0, duration, n_orig)
    t_target = np.arange(0, duration, 1 / target_fs)
    resampled = np.interp(t_target, t_orig, signal.flatten())
    return resampled


def _extract_hr_hrv(bvp: np.ndarray,
                    fs_bvp: int = 64,
                    target_fs: int = 4):
    """
    Detect systolic peaks in BVP signal.
    Compute instantaneous HR (bpm) and RMSSD-based HRV (ms).
    Resample both to target_fs so they align with EDA/TEMP.

    Returns
    -------
    hr_resampled  : np.ndarray  shape (T,)
    hrv_resampled : np.ndarray  shape (T,)
    """
    from scipy.signal import find_peaks, butter, filtfilt

    # Band-pass filter BVP (0.5 – 8 Hz) to isolate cardiac component
    nyq = fs_bvp / 2.0
    b, a = butter(4, [0.5 / nyq, 8.0 / nyq], btype='band')
    bvp_filtered = filtfilt(b, a, bvp.flatten())

    # Detect R-peaks (minimum distance = 400 ms)
    min_dist = int(fs_bvp * 0.4)
    peaks, _ = find_peaks(bvp_filtered, distance=min_dist, height=0)

    total_duration = len(bvp) / fs_bvp
    target_times   = np.arange(0, total_duration, 1 / target_fs)

    # Fallback if too few peaks detected
    if len(peaks) < 4:
        return (np.full(len(target_times), 70.0),
                np.full(len(target_times), 30.0))

    # Instantaneous HR at each detected peak
    rr_seconds  = np.diff(peaks) / fs_bvp      # RR intervals in seconds
    inst_hr     = 60.0 / rr_seconds            # bpm
    hr_times    = peaks[1:] / fs_bvp           # time of each HR estimate

    # RMSSD in a rolling 10-beat window
    hrv_vals  = []
    hrv_times = []
    for i in range(len(rr_seconds)):
        window = rr_seconds[max(0, i - 9): i + 1]
        if len(window) > 1:
            rmssd = np.sqrt(np.mean(np.diff(window * 1000) ** 2))  # ms
        else:
            rmssd = 30.0
        hrv_vals.append(rmssd)
        hrv_times.append(hr_times[i])

    hrv_vals  = np.array(hrv_vals)
    hrv_times = np.array(hrv_times)

    # Interpolate HR and HRV onto the target timeline
    hr_resampled = np.interp(
        target_times, hr_times, inst_hr,
        left=inst_hr[0], right=inst_hr[-1])

    hrv_resampled = np.interp(
        target_times, hrv_times, hrv_vals,
        left=hrv_vals[0], right=hrv_vals[-1])

    return hr_resampled, hrv_resampled


def _bvp_rms_envelope(bvp: np.ndarray,
                       fs_bvp: int = 64,
                       target_fs: int = 4) -> np.ndarray:
    """
    Compute block-wise RMS energy of BVP and resample to target_fs.
    This captures signal energy as a proxy feature.
    """
    block_size = fs_bvp // target_fs           # samples per block
    n_blocks   = len(bvp) // block_size
    rms = np.array([
        np.sqrt(np.mean(bvp[i * block_size: (i + 1) * block_size] ** 2))
        for i in range(n_blocks)
    ])
    # Interpolate to match exact length of other resampled signals
    t_rms    = np.arange(n_blocks) / target_fs
    total_t  = len(bvp) / fs_bvp
    t_target = np.arange(0, total_t, 1 / target_fs)
    return np.interp(t_target, t_rms, rms)


def load_subject(subject_path: str):
    """
    Load and align signals for a single WESAD subject.

    Parameters
    ----------
    subject_path : str
        Path to the subject folder, e.g. 'data/S2'

    Returns
    -------
    features : np.ndarray  shape (T, 5)
        Columns: [EDA, BVP_RMS, TEMP, HR, HRV]  all at TARGET_FS
    labels   : np.ndarray  shape (T,)
        Remapped labels: 0=baseline, 1=stress, 2=amusement
        Timepoints with labels 0 or 4 are excluded (returned as -1).
    """
    subject_id   = os.path.basename(subject_path)
    pkl_file     = os.path.join(subject_path, f'{subject_id}.pkl')

    if not os.path.exists(pkl_file):
        raise FileNotFoundError(f'PKL file not found: {pkl_file}')

    with open(pkl_file, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    wrist = data['signal']['wrist']

    # ── Raw signals ────────────────────────────────────────────────────────
    eda_raw  = wrist['EDA'].flatten()    # (T_eda,)   at 4 Hz
    bvp_raw  = wrist['BVP'].flatten()    # (T_bvp,)   at 64 Hz
    temp_raw = wrist['TEMP'].flatten()   # (T_temp,)  at 4 Hz

    # Raw labels are at 700 Hz (chest label stream)
    labels_raw = data['label'].flatten() # (T_label,) at 700 Hz

    # ── Resample everything to TARGET_FS (4 Hz) ───────────────────────────
    eda_4   = _resample_to_target(eda_raw,   FS_EDA,   TARGET_FS)
    temp_4  = _resample_to_target(temp_raw,  FS_TEMP,  TARGET_FS)
    bvp_rms = _bvp_rms_envelope(bvp_raw,    FS_BVP,   TARGET_FS)

    # HR and HRV derived from BVP, already resampled to TARGET_FS
    hr_4, hrv_4 = _extract_hr_hrv(bvp_raw, FS_BVP, TARGET_FS)

    # Labels: resample 700 Hz → 4 Hz using nearest-neighbour (floor index)
    label_duration = len(labels_raw) / FS_LABEL   # seconds
    t_label        = np.arange(0, label_duration, 1 / TARGET_FS)
    label_indices  = np.floor(t_label * FS_LABEL).astype(int)
    label_indices  = np.clip(label_indices, 0, len(labels_raw) - 1)
    labels_4       = labels_raw[label_indices]

    # ── Align all signals to the shortest length ──────────────────────────
    min_len = min(len(eda_4), len(bvp_rms), len(temp_4),
                  len(hr_4), len(hrv_4), len(labels_4))

    features = np.stack([
        eda_4[:min_len],
        bvp_rms[:min_len],
        temp_4[:min_len],
        hr_4[:min_len],
        hrv_4[:min_len],
    ], axis=1)                                # (min_len, 5)

    labels_aligned = labels_4[:min_len]

    # ── Remap labels (keep only 1, 2, 3) ─────────────────────────────────
    remap = {1: 0, 2: 1, 3: 2}
    labels_remapped = np.array([
        remap.get(int(l), -1) for l in labels_aligned
    ])

    return features, labels_remapped


def load_all_subjects(data_dir: str):
    """
    Load all subjects found in data_dir.
    Subjects with label == -1 are excluded per-sample.

    Returns
    -------
    features : np.ndarray  shape (N_total, 5)
    labels   : np.ndarray  shape (N_total,)
    feature_names : list of str
    """
    feature_names = ['EDA', 'BVP_RMS', 'TEMP', 'HR', 'HRV']
    all_features, all_labels = [], []

    subject_dirs = sorted([
        os.path.join(data_dir, d)
        for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])

    if not subject_dirs:
        raise RuntimeError(f'No subject folders found in: {data_dir}')

    for sdir in subject_dirs:
        sid = os.path.basename(sdir)
        print(f'  Loading {sid}...')
        try:
            feats, labels = load_subject(sdir)
        except FileNotFoundError as e:
            print(f'    Skipping — {e}')
            continue

        # Remove undefined label rows
        valid_mask = labels != -1
        feats  = feats[valid_mask]
        labels = labels[valid_mask]

        all_features.append(feats)
        all_labels.append(labels)
        print(f'    {sid}: {feats.shape[0]} valid samples, '
              f'classes={dict(zip(*np.unique(labels, return_counts=True)))}')

    if not all_features:
        raise RuntimeError('No subjects were loaded successfully.')

    X = np.vstack(all_features)
    y = np.hstack(all_labels)
    return X, y, feature_names