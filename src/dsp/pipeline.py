import numpy as np
import scipy.signal

from src.contracts import MAX_PIPE_LENGTH_M, SAMPLING_RATE, SIGNAL_LENGTH, validate_signal_array


def bandpass_filter(
    signal: np.ndarray,
    lowcut: float = 10.0,
    highcut: float = 250.0,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase 4th order Butterworth bandpass filter (10-250 Hz default)."""
    nyquist = 0.5 * SAMPLING_RATE
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = scipy.signal.butter(order, [low, high], btype="bandpass")
    filtered = scipy.signal.filtfilt(b, a, signal)
    return filtered.astype(np.float32)


def compute_fft(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns (freqs, magnitudes) of length 2001 via np.fft.rfftfreq and np.abs(np.fft.rfft(signal))."""
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / SAMPLING_RATE)
    magnitudes = np.abs(np.fft.rfft(signal))
    return freqs.astype(np.float32), magnitudes.astype(np.float32)


def estimate_tof_distance(
    tx_pulse: np.ndarray,
    rx_signal: np.ndarray,
    temp_celsius: float = 20.0,
    pipe_length_m: float = MAX_PIPE_LENGTH_M,
) -> float:
    """Computes positive-lag cross-correlation peak via scipy.signal.correlate and converts lag to meters.

    Takes temperature into account for speed of sound calculation: c(T) = 331.3 + 0.606 * T.
    Subtracts direct microphone pickup if present and searches for reflection echoes.
    """
    speed_of_sound = 331.3 + (0.606 * temp_celsius)

    # Clean direct coupling from receiver if present
    rx_work = np.copy(rx_signal).astype(np.float64)
    tx_work = np.copy(tx_pulse).astype(np.float64)

    tx_energy = np.sum(tx_work**2)
    if tx_energy > 1e-12 and len(rx_work) >= len(tx_work):
        lead_dot = np.sum(rx_work[: len(tx_work)] * tx_work)
        lead_scale = lead_dot / tx_energy
        # If strong direct pickup (e.g. ~0.85 coupling), cancel it to isolate reflections
        if lead_scale > 0.35:
            rx_work[: len(tx_work)] -= lead_scale * tx_work

    # Cross-correlate rx with transmitted pulse
    corr = scipy.signal.correlate(rx_work, tx_work, mode="full")
    lags = scipy.signal.correlation_lags(len(rx_work), len(tx_work), mode="full")

    # Focus on positive lags corresponding to physically plausible distances
    # Distance min 0.4 m to pipe_length_m
    min_dist_m = 0.4
    max_dist_m = max(pipe_length_m, 1.0)
    min_lag = int(np.floor(2.0 * min_dist_m * SAMPLING_RATE / speed_of_sound))
    max_lag = int(np.ceil(2.0 * max_dist_m * SAMPLING_RATE / speed_of_sound))

    valid_mask = (lags >= max(min_lag, 1)) & (lags <= min(max_lag, len(rx_work) - 1))
    if not np.any(valid_mask):
        return 0.0

    valid_corr = np.abs(corr[valid_mask])
    valid_lags = lags[valid_mask]

    peak_local_idx = int(np.argmax(valid_corr))
    best_lag = float(valid_lags[peak_local_idx])

    # Parabolic sub-sample interpolation for millimeter accuracy
    peak_full_idx = np.where(valid_mask)[0][peak_local_idx]
    if 0 < peak_full_idx < len(corr) - 1:
        y0 = float(corr[peak_full_idx - 1])
        y1 = float(corr[peak_full_idx])
        y2 = float(corr[peak_full_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) < 1.0:
                best_lag += delta

    # Convert two-way travel time delay to one-way distance: d = (tau * c) / 2
    time_delay = best_lag / SAMPLING_RATE
    estimated_distance = float((time_delay * speed_of_sound) / 2.0)
    return max(0.0, estimated_distance)


def preprocess_for_model(
    raw_signal: np.ndarray,
    mean: float = 0.0,
    std: float = 1.0,
) -> np.ndarray:
    """Filters, standardizes, and reshapes to (1, 4000) float32."""
    validated = validate_signal_array(raw_signal)
    filtered = bandpass_filter(validated)
    std_val = std if abs(std) > 1e-8 else 1.0
    standardized = (filtered - mean) / std_val
    reshaped = standardized.reshape(1, SIGNAL_LENGTH).astype(np.float32)
    return reshaped

