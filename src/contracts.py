from typing import Dict, List, TypedDict
import numpy as np

SAMPLING_RATE: int = 8000
SIGNAL_DURATION_SEC: float = 0.5
SIGNAL_LENGTH: int = 4000  # SAMPLING_RATE * SIGNAL_DURATION_SEC
SPEED_OF_SOUND_MPS: float = 343.0
MAX_PIPE_LENGTH_M: float = 50.0

CLOG_CLASSES: Dict[int, str] = {
    0: "Clear",
    1: "Minor",
    2: "Moderate",
    3: "Severe",
}
NUM_CLASSES: int = 4


class PredictionResult(TypedDict):
    distance_m: float
    severity_class: int
    severity_label: str
    probabilities: List[float]
    tof_estimate_m: float


def validate_signal_array(signal: np.ndarray) -> np.ndarray:
    """Asserts 1D np.ndarray of exact shape (4000,), raises ValueError on NaN / Inf, casts to np.float32."""
    if not isinstance(signal, np.ndarray):
        raise ValueError(f"Expected numpy ndarray, got {type(signal)}")
    if signal.ndim != 1 or signal.shape != (SIGNAL_LENGTH,):
        raise ValueError(
            f"Expected 1D signal with shape ({SIGNAL_LENGTH},), got shape {signal.shape} and ndim {signal.ndim}"
        )
    if np.isnan(signal).any() or np.isinf(signal).any():
        raise ValueError("Signal contains NaN or Inf values")
    return signal.astype(np.float32)

