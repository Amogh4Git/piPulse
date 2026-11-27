from pathlib import Path
from typing import List, Optional
import numpy as np
import torch
import torch.nn.functional as F

from src.contracts import CLOG_CLASSES, NUM_CLASSES, PredictionResult
from src.logger import get_logger
from src.models.multitask_cnn import MultiTaskSewerCNN

logger = get_logger("inference")


class MockSewerPredictor:
    """Deterministic RMS-derived dummy predictor allowing immediate API and React testing

    before trained neural network weights exist.
    """

    def __init__(self):
        logger.info("Instantiated MockSewerPredictor")

    def predict(
        self,
        processed_signal: np.ndarray,
        tof_estimate_m: float = 0.0,
    ) -> PredictionResult:
        """Deterministic inference based on signal RMS energy and classical ToF."""
        sig = np.asarray(processed_signal, dtype=np.float32).flatten()
        rms = float(np.sqrt(np.mean(sig**2)))

        # Categorize into severity based on signal energy
        if rms < 0.35:
            cls_id = 0
            base_probs = [0.94, 0.03, 0.02, 0.01]
            dist_m = 0.0
        elif rms < 0.70:
            cls_id = 1
            base_probs = [0.05, 0.88, 0.05, 0.02]
            dist_m = float(tof_estimate_m if tof_estimate_m > 0 else 12.0)
        elif rms < 1.20:
            cls_id = 2
            base_probs = [0.02, 0.06, 0.86, 0.06]
            dist_m = float(tof_estimate_m if tof_estimate_m > 0 else 15.5)
        else:
            cls_id = 3
            base_probs = [0.01, 0.02, 0.07, 0.90]
            dist_m = float(tof_estimate_m if tof_estimate_m > 0 else 8.5)

        # Ensure probabilities strictly sum to 1.0
        prob_sum = sum(base_probs)
        normalized_probs = [float(p / prob_sum) for p in base_probs]

        return {
            "distance_m": float(round(dist_m, 3)),
            "severity_class": int(cls_id),
            "severity_label": CLOG_CLASSES[cls_id],
            "probabilities": normalized_probs,
            "tof_estimate_m": float(round(tof_estimate_m, 3)),
        }


class PyTorchSewerPredictor:
    """Production Multi-Task 1D-CNN predictor loading trained PyTorch weights."""

    def __init__(self, weights_path: str = "weights/best_model.pt", device: Optional[str] = None):
        self.weights_path = Path(weights_path)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = MultiTaskSewerCNN(in_channels=1, num_classes=NUM_CLASSES).to(self.device)
        self._load_weights()
        self.model.eval()

    def _load_weights(self) -> None:
        if self.weights_path.is_file():
            checkpoint = torch.load(self.weights_path, map_location=self.device)
            state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            self.model.load_state_dict(state_dict)
            logger.info(f"Loaded MultiTaskSewerCNN weights from {self.weights_path}")
        else:
            logger.warning(
                f"Weights checkpoint not found at {self.weights_path}; initializing model with random weights."
            )

    @torch.no_grad()
    def predict(
        self,
        processed_signal: np.ndarray,
        tof_estimate_m: float = 0.0,
    ) -> PredictionResult:
        """Inference wrapper returning PredictionResult."""
        sig = np.asarray(processed_signal, dtype=np.float32)
        if sig.ndim == 1:
            tensor = torch.from_numpy(sig).unsqueeze(0).unsqueeze(0).to(self.device)
        elif sig.ndim == 2:
            tensor = torch.from_numpy(sig).unsqueeze(0).to(self.device)
        elif sig.ndim == 3:
            tensor = torch.from_numpy(sig).to(self.device)
        else:
            raise ValueError(f"Unsupported tensor shape {sig.shape}")

        pred_dist, class_logits = self.model(tensor)
        probs = F.softmax(class_logits, dim=-1).squeeze(0).cpu().numpy()
        pred_cls = int(np.argmax(probs))
        raw_dist = float(pred_dist.squeeze().cpu().item())

        # If Clear pipe predicted, distance is 0.0
        if pred_cls == 0:
            final_dist = 0.0
        else:
            final_dist = max(0.0, raw_dist)

        # Normalize probabilities to strictly sum to 1.0
        prob_list = [float(p) for p in probs]
        prob_sum = sum(prob_list)
        if abs(prob_sum - 1.0) > 1e-6 and prob_sum > 0:
            prob_list = [p / prob_sum for p in prob_list]

        return {
            "distance_m": float(round(final_dist, 3)),
            "severity_class": pred_cls,
            "severity_label": CLOG_CLASSES.get(pred_cls, "Unknown"),
            "probabilities": prob_list,
            "tof_estimate_m": float(round(tof_estimate_m, 3)),
        }

