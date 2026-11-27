from typing import Any, Dict, Optional, Tuple
import numpy as np

from src.contracts import (
    CLOG_CLASSES,
    MAX_PIPE_LENGTH_M,
    SAMPLING_RATE,
    SIGNAL_DURATION_SEC,
    SIGNAL_LENGTH,
    validate_signal_array,
)
from src.simulation.csdi_loader import compute_pipe_attenuation

SEVERITY_RATIO_RANGES: Dict[int, Tuple[float, float]] = {
    0: (0.00, 0.05),
    1: (0.10, 0.30),
    2: (0.31, 0.70),
    3: (0.71, 0.98),
}


def compute_speed_of_sound(temp_celsius: float = 20.0) -> float:
    """Returns temperature-dependent speed of sound in air: c(T) = 331.3 + (0.606 * temp_celsius) m/s."""
    return float(331.3 + (0.606 * float(temp_celsius)))


def compute_reflection_coefficient(
    severity_class: int,
    clog_ratio: Optional[float] = None,
) -> float:
    """Computes acoustic reflection coefficient: Γ = clog_ratio / (2.0 - clog_ratio).

    Strictly increases across severity classes 0 < 1 < 2 < 3.
    """
    if clog_ratio is None:
        low, high = SEVERITY_RATIO_RANGES.get(severity_class, (0.0, 0.05))
        clog_ratio = 0.5 * (low + high)
    clamped_ratio = float(np.clip(clog_ratio, 0.0, 0.999))
    gamma = clamped_ratio / (2.0 - clamped_ratio)
    return float(gamma)


def generate_tx_pulse(
    freq_hz: float = 80.0,
    pulse_duration_sec: float = 0.025,
) -> np.ndarray:
    """Generates Hanning-windowed sine wave carrier (60–120 Hz)."""
    num_samples = int(round(pulse_duration_sec * SAMPLING_RATE))
    t = np.arange(num_samples) / SAMPLING_RATE
    # Hanning window
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / pulse_duration_sec))
    carrier = np.sin(2.0 * np.pi * freq_hz * t)
    pulse = (window * carrier).astype(np.float32)
    # Peak normalization
    max_val = np.max(np.abs(pulse))
    if max_val > 0:
        pulse = pulse / max_val
    return pulse


def generate_urban_rumble(
    rng: np.random.Generator,
    max_rumble_hz: float = 55.0,
    n_samples: int = SIGNAL_LENGTH,
) -> np.ndarray:
    """Synthesizes colored 1 / sqrt(f) low-frequency traffic and wastewater flow rumble

    across 5–55 Hz via inverse real FFT (irfft).
    """
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SAMPLING_RATE)
    n_bins = len(freqs)
    spectrum = np.zeros(n_bins, dtype=np.complex128)

    # Infrasonic/low-frequency band: 5 Hz to max_rumble_hz
    mask = (freqs >= 5.0) & (freqs <= max_rumble_hz)
    if np.any(mask):
        f_active = freqs[mask]
        amplitudes = 1.0 / np.sqrt(f_active)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=len(f_active))
        spectrum[mask] = amplitudes * np.exp(1j * phases)

    rumble = np.fft.irfft(spectrum, n=n_samples)
    std_val = float(np.std(rumble))
    if std_val > 1e-12:
        rumble = (rumble - np.mean(rumble)) / std_val
    return rumble.astype(np.float32)


def inject_realistic_noise(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    rumble_weight: float = 0.45,
) -> np.ndarray:
    """Blends broadband AWGN and colored urban rumble, scaling total noise power to match target snr_db."""
    sig_power = float(np.mean(signal**2))
    if sig_power <= 1e-12:
        sig_power = 1.0

    target_noise_power = sig_power / (10.0 ** (float(snr_db) / 10.0))

    # Generate unit-variance broadband AWGN
    awgn = rng.normal(0.0, 1.0, size=len(signal)).astype(np.float32)
    awgn_std = float(np.std(awgn))
    if awgn_std > 1e-12:
        awgn = (awgn - np.mean(awgn)) / awgn_std

    # Generate unit-variance low-frequency urban rumble
    rumble = generate_urban_rumble(rng, max_rumble_hz=55.0, n_samples=len(signal))

    # Blend noise components
    w_rumble = float(np.clip(rumble_weight, 0.0, 1.0))
    w_awgn = 1.0 - w_rumble
    blended_noise = (w_awgn * awgn) + (w_rumble * rumble)

    # Normalize blended noise strictly to unit variance
    blended_std = float(np.std(blended_noise))
    if blended_std > 1e-12:
        blended_noise = (blended_noise - np.mean(blended_noise)) / blended_std

    # Scale to match target noise power
    scaled_noise = blended_noise * np.sqrt(target_noise_power)
    noisy_signal = signal + scaled_noise
    return noisy_signal.astype(np.float32)


def simulate_pipe_signal(
    distance_m: float,
    severity_class: int,
    pipe_length_m: float,
    diameter_mm: float,
    slope: float,
    pipe_id: str = "P-001",
    snr_db: float = 20.0,
    temp_celsius: float = 20.0,
    max_reverb_bounces: int = 3,
    emitter_reflectivity: float = 0.65,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Simulates 1D acoustic plane-wave propagation inside cylindrical sewer pipe:

    c(T) = 331.3 + 0.606 * T
    Γ = r_clog / (2 - r_clog)
    G_b = Γ^b * (0.65)^(b-1) * exp(-alpha * 2 * b * d)
    Adds direct mic pickup (rx = tx * 0.85), multi-bounce echoes, and far-end reflection.
    Scales rumble_weight by pipe slope and adds realistic blended noise.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    speed_of_sound = compute_speed_of_sound(temp_celsius)
    alpha = compute_pipe_attenuation(diameter_mm, freq_hz=80.0)

    # Clog ratio based on class
    low_r, high_r = SEVERITY_RATIO_RANGES.get(severity_class, (0.0, 0.05))
    clog_ratio = float(rng.uniform(low_r, high_r))
    gamma = compute_reflection_coefficient(severity_class, clog_ratio)

    # Transmitter pulse (carrier = 80 Hz, pulse duration = 25 ms)
    tx_pulse = generate_tx_pulse(freq_hz=80.0, pulse_duration_sec=0.025)
    pulse_len = len(tx_pulse)

    # Direct microphone pickup initialized as rx = tx.copy() * 0.85
    rx = np.zeros(SIGNAL_LENGTH, dtype=np.float32)
    rx[:pulse_len] = tx_pulse * 0.85

    # If clogged (severity > 0 or distance > 0), sum multi-bounce echoes
    clog_distance = float(distance_m) if severity_class > 0 else 0.0
    if severity_class > 0 and clog_distance > 0.1:
        for b in range(1, max_reverb_bounces + 1):
            tau_b = (2.0 * b * clog_distance) / speed_of_sound
            sample_delay = int(round(tau_b * SAMPLING_RATE))
            if sample_delay >= SIGNAL_LENGTH:
                break
            # G_b = Γ^b * (emitter_reflectivity)^(b - 1) * exp(-alpha * 2 * b * d)
            gain_b = (gamma ** b) * (emitter_reflectivity ** (b - 1)) * np.exp(-alpha * 2.0 * b * clog_distance)
            echo = tx_pulse * gain_b
            end_idx = min(sample_delay + pulse_len, SIGNAL_LENGTH)
            valid_len = end_idx - sample_delay
            rx[sample_delay:end_idx] += echo[:valid_len]

    # Far-end manhole reflection at 2 * pipe_length_m
    tau_far = (2.0 * pipe_length_m) / speed_of_sound
    sample_far = int(round(tau_far * SAMPLING_RATE))
    if sample_far < SIGNAL_LENGTH:
        # Transmission attenuation past clog and pipe walls
        far_end_reflectivity = 0.5 * (1.0 - clog_ratio)
        gain_far = far_end_reflectivity * np.exp(-alpha * 2.0 * pipe_length_m)
        far_echo = tx_pulse * gain_far
        end_far = min(sample_far + pulse_len, SIGNAL_LENGTH)
        valid_far = end_far - sample_far
        rx[sample_far:end_far] += far_echo[:valid_far]

    # Scales rumble_weight by pipe slope (steeper pipes induce more gravity-driven wastewater turbulence)
    rumble_weight = float(np.clip(0.35 + 5.0 * slope, 0.20, 0.70))

    # Inject realistic noise matching target snr_db
    noisy_rx = inject_realistic_noise(rx, snr_db, rng, rumble_weight=rumble_weight)
    validated_rx = validate_signal_array(noisy_rx)

    metadata = {
        "pipe_id": pipe_id,
        "severity_class": int(severity_class),
        "severity_label": CLOG_CLASSES.get(severity_class, "Unknown"),
        "clog_ratio": float(round(clog_ratio, 4)),
        "reflection_coefficient": float(round(gamma, 4)),
        "distance_m": float(round(clog_distance, 3)),
        "pipe_length_m": float(round(pipe_length_m, 2)),
        "diameter_mm": int(diameter_mm),
        "slope": float(round(slope, 4)),
        "snr_db": float(round(snr_db, 2)),
        "temp_celsius": float(round(temp_celsius, 2)),
        "speed_of_sound_mps": float(round(speed_of_sound, 2)),
        "attenuation_alpha": float(round(alpha, 6)),
        "rumble_weight": float(round(rumble_weight, 4)),
    }

    return validated_rx, metadata

