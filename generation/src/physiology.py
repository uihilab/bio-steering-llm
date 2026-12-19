"""Offline WESAD processing. Full-record zero-phase filters are not causal streaming."""
import math
import os
import pickle
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, decimate, find_peaks

FS = 700                                   # RespiBAN native rate (Hz)
WINDOW_SIZE = 60                            # epoch length (s)
SAMPLES_PER_WINDOW = WINDOW_SIZE * FS       # 42,000 samples @ 700 Hz

DECIM = 20                                  # decimation factor for slow channels
FS_SLOW = FS // DECIM                       # 35 Hz
SAMPLES_PER_WINDOW_SLOW = WINDOW_SIZE * FS_SLOW

BALANCE_CLASSES = False
RNG_SEED = 20240724

# =============================================================================
# 2. COHORT-DERIVED EQUATION COEFFICIENTS
# =============================================================================

WEIGHTS = {
    'eda_tonic':  +0.3062,
    'hr':         +0.2387,
    'temp':       +0.1672,
    'resp':       -0.0454,
    'eda_phasic': +0.1392,
    'hrv':        -0.0962,
    'emg':        +0.0071,
}

FEATURE_ORDER = ['eda_tonic', 'hr', 'temp', 'resp', 'eda_phasic', 'hrv', 'emg']

# =============================================================================
# 3. ALPHA MAPPING (Direct 1-to-1 Clamping)
# =============================================================================

ALPHA_MIN = 0.0
ALPHA_MAX = 6.0


# =============================================================================
# 4. FILTER UTILITIES (inlined from new_cal.py)
# =============================================================================

def sos_filter(data, cutoff, fs, btype, order=2):
    """Zero-phase Butterworth filter in SOS form."""
    wn = np.asarray(cutoff, dtype=float) / (0.5 * fs)
    sos = butter(order, wn, btype=btype, output='sos')
    return sosfiltfilt(sos, data)


def robust_scale(x):
    """MAD-based scale estimate."""
    mad = np.median(np.abs(x - np.median(x)))
    return 1.4826 * mad


# =============================================================================
# 5. ECG R-PEAK DETECTION + RR METRICS (inlined from new_cal.py)
# =============================================================================

def detect_r_peaks(ecg, fs=FS):
    """Pan-Tompkins inspired R-peak detection."""
    ecg = np.asarray(ecg, dtype=float)
    if len(ecg) < fs:
        return np.array([], dtype=int)

    ecg_bp = sos_filter(ecg, [5.0, 15.0], fs, 'band', order=2)
    deriv = np.ediff1d(ecg_bp, to_begin=0.0)
    squared = deriv ** 2

    int_win = max(1, int(round(0.150 * fs)))
    integrated = np.convolve(squared, np.ones(int_win) / int_win, mode='same')
    refractory = int(round(0.25 * fs))

    seed_thr = 0.5 * np.percentile(integrated, 95)
    cand, _ = find_peaks(integrated, height=seed_thr, distance=refractory)
    if len(cand) < 3:
        return np.array([], dtype=int)

    thr = 0.40 * np.median(integrated[cand])
    peaks, _ = find_peaks(integrated, height=thr, distance=refractory)
    if len(peaks) < 3:
        return np.array([], dtype=int)

    search = int(round(0.05 * fs))
    refined = np.empty(len(peaks), dtype=int)
    for i, p in enumerate(peaks):
        a = max(0, p - search)
        b = min(len(ecg_bp), p + search + 1)
        refined[i] = a + int(np.argmax(np.abs(ecg_bp[a:b])))
    return np.unique(refined)


def rr_metrics(peaks, fs=FS):
    """HR and RMSSD from R-R intervals."""
    if len(peaks) < 4:
        return np.nan, np.nan

    rr = np.diff(peaks) / fs * 1000.0
    ok = (rr >= 300.0) & (rr <= 2000.0)
    local_med = pd.Series(rr).rolling(5, center=True, min_periods=1).median().to_numpy()
    with np.errstate(invalid='ignore'):
        ok &= np.abs(rr - local_med) <= 0.20 * local_med

    if ok.sum() < 3:
        return np.nan, np.nan

    hr = 60000.0 / np.mean(rr[ok])

    adjacent = ok[:-1] & ok[1:]
    if adjacent.sum() < 2:
        return hr, np.nan
    succ_diff = np.diff(rr)[adjacent]
    rmssd = float(np.sqrt(np.mean(succ_diff ** 2)))
    return float(hr), rmssd


# =============================================================================
# 6. FEATURE EXTRACTION (one 60-second window)
# =============================================================================

def extract_features_from_window(ecg_win, eda_tonic_win, eda_phasic_win,
                                 resp_filt_win, emg_win, temp_win):
    """Extract 7 physiological markers from a single 60s window."""
    f = {}

    # HR / HRV
    peaks = detect_r_peaks(ecg_win, FS)
    f['hr'], f['hrv'] = rr_metrics(peaks, FS)

    # EDA tonic (SCL)
    f['eda_tonic'] = float(np.mean(eda_tonic_win))

    # EDA phasic (SCR peak amplitudes)
    eda_phasic = np.asarray(eda_phasic_win, dtype=float)
    scr_peaks, _ = find_peaks(eda_phasic, distance=int(1.0 * FS_SLOW), height=0.01)
    f['eda_phasic'] = float(np.sum(eda_phasic[scr_peaks])) if len(scr_peaks) else 0.0

    # Respiration rate
    resp_filt = np.asarray(resp_filt_win, dtype=float)
    prom = 0.30 * robust_scale(resp_filt)
    if not np.isfinite(prom) or prom <= 0:
        prom = None
    resp_peaks, _ = find_peaks(resp_filt, distance=int(2.0 * FS_SLOW), prominence=prom)
    f['resp'] = len(resp_peaks) / WINDOW_SIZE * 60.0

    # EMG RMS
    emg_filt = sos_filter(emg_win, 20.0, FS, 'high', order=2)
    f['emg'] = float(np.sqrt(np.mean(emg_filt ** 2)))

    # Chest temperature
    f['temp'] = float(np.mean(temp_win))

    return f


# =============================================================================
# 7. WESAD DATA LOADER & 60-SECOND WINDOW SEGMENTER
# =============================================================================

def load_subject_windows(subject_id, wesad_path, balance=False):
    """
    Load a WESAD subject's pickle file, segment into 60-second windows,
    extract features, and return baseline and stress DataFrames.
    """
    pickle_path = os.path.join(wesad_path, subject_id, f'{subject_id}.pkl')
    if not os.path.exists(pickle_path):
        print(f"  File not found: {pickle_path}")
        return None

    print(f"  Loading {pickle_path}...")
    with open(pickle_path, 'rb') as fh:
        data = pickle.load(fh, encoding='latin1')

    chest  = data['signal']['chest']
    labels = np.asarray(data['label']).flatten()

    ecg = chest['ECG'].flatten().astype(float)
    emg = chest['EMG'].flatten().astype(float)

    # Decimate slow channels ONCE over the full recording
    eda_d  = decimate(chest['EDA'].flatten().astype(float),  DECIM, ftype='fir', zero_phase=True)
    resp_d = decimate(chest['Resp'].flatten().astype(float), DECIM, ftype='fir', zero_phase=True)
    temp_d = decimate(chest['Temp'].flatten().astype(float), DECIM, ftype='fir', zero_phase=True)

    # Filter slow channels ONCE over the full recording
    eda_tonic_d  = sos_filter(eda_d, 0.05, FS_SLOW, 'low', order=2)
    eda_phasic_d = eda_d - eda_tonic_d
    resp_filt_d  = sos_filter(resp_d, 1.0, FS_SLOW, 'low', order=2)

    baseline_features, stress_features = [], []
    num_windows = len(labels) // SAMPLES_PER_WINDOW

    for w in range(num_windows):
        s, e   = w * SAMPLES_PER_WINDOW,      (w + 1) * SAMPLES_PER_WINDOW
        ss, se = w * SAMPLES_PER_WINDOW_SLOW,  (w + 1) * SAMPLES_PER_WINDOW_SLOW
        if se > min(len(eda_tonic_d), len(resp_filt_d), len(temp_d)):
            break

        win_labels = labels[s:e]
        if np.all(win_labels == 1):
            target = baseline_features
        elif np.all(win_labels == 2):
            target = stress_features
        else:
            continue

        features = extract_features_from_window(
            ecg[s:e], eda_tonic_d[ss:se], eda_phasic_d[ss:se],
            resp_filt_d[ss:se], emg[s:e], temp_d[ss:se])
        features.update(original_window=w, start_sample=s, end_sample=e,
                        start_seconds=s / FS, end_seconds=e / FS)
        target.append(features)

    columns = FEATURE_ORDER + ["original_window", "start_sample", "end_sample", "start_seconds", "end_seconds"]
    df_base = pd.DataFrame(baseline_features, columns=columns).replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_ORDER)
    df_stress = pd.DataFrame(stress_features, columns=columns).replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_ORDER)
    rejected = {"baseline": len(baseline_features) - len(df_base), "stress": len(stress_features) - len(df_stress)}

    # Class balancing
    if balance and len(df_base) and len(df_stress):
        n = min(len(df_base), len(df_stress))
        rng = np.random.default_rng(RNG_SEED)
        if len(df_base) > n:
            df_base = df_base.iloc[np.sort(rng.choice(len(df_base), n, replace=False))]
        if len(df_stress) > n:
            df_stress = df_stress.iloc[np.sort(rng.choice(len(df_stress), n, replace=False))]

    for frame in (df_base, df_stress):
        frame.attrs.update(rejected_windows=rejected, window_seconds=WINDOW_SIZE, stride_seconds=WINDOW_SIZE,
                           filtering="offline_full_record_zero_phase", balanced=balance)
    return df_base.reset_index(drop=True), df_stress.reset_index(drop=True)


def calibrate_baseline(frame, calibration_seconds=300):
    """Use an explicit initial resting period, independent of class balancing.

    A zero duration requests all resting windows for historical sensitivity checks.
    """
    if calibration_seconds < 0:
        raise ValueError("Calibration duration cannot be negative.")
    if frame.empty:
        raise ValueError("No usable baseline windows.")
    if calibration_seconds:
        start = float(frame.start_seconds.min())
        calibration = frame[frame.end_seconds <= start + calibration_seconds]
    else:
        calibration = frame
    if len(calibration) < 3:
        raise ValueError("At least three usable baseline calibration windows are required.")
    means = calibration[FEATURE_ORDER].mean().to_dict()
    stds = calibration[FEATURE_ORDER].std(ddof=1).to_dict()
    return means, stds, calibration.original_window.astype(int).tolist()


def calculate_z_stress(features, baseline_means, baseline_stds, weights=None):
    weights = WEIGHTS if weights is None else weights
    if set(weights) != set(FEATURE_ORDER):
        raise ValueError("Weights must define exactly the seven physiological features.")
    scores, contributions = {}, {}
    for feature in FEATURE_ORDER:
        value, mean, std, weight = map(float, (features[feature], baseline_means[feature],
                                              baseline_stds[feature], weights[feature]))
        if not all(math.isfinite(x) for x in (value, mean, std, weight)) or std < 0:
            raise ValueError(f"Invalid physiological value or baseline for {feature}")
        # Constant markers contribute zero and are explicitly flagged by diagnostics.
        scores[feature] = (value - mean) / std if std > 1e-8 else 0.0
        contributions[feature] = weight * scores[feature]
    total = sum(contributions.values())
    if not math.isfinite(total):
        raise ValueError("Non-finite composite stress index.")
    return total, scores, contributions


def stress_diagnostics(stds, scores):
    return {"inactive_baseline_markers": [f for f in FEATURE_ORDER if stds[f] <= 1e-8],
            "large_standardized_markers": [f for f in FEATURE_ORDER if abs(scores[f]) > 10],
            "note": "Magnitude flags are diagnostics, not clinical thresholds; values are not clipped."}


def z_stress_to_alpha(z_stress, alpha_max=6.0):
    value, ceiling = float(z_stress), float(alpha_max)
    if not math.isfinite(value) or not math.isfinite(ceiling) or ceiling < 0:
        raise ValueError("Stress and alpha ceiling must be finite; ceiling must be nonnegative.")
    return min(max(value, 0.0), ceiling)


