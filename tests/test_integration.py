import numpy as np
import pytest
import torch

from src.contracts import SIGNAL_LENGTH, validate_signal_array
from src.models.inference import MockSewerPredictor, PyTorchSewerPredictor
from src.models.multitask_cnn import MultiTaskSewerCNN


def test_validate_signal_array_contracts():
    """Verifies validate_signal_array() rejects malformed shapes and NaNs, casting valid arrays to np.float32."""
    # Valid signal (4000,)
    valid = np.zeros(SIGNAL_LENGTH, dtype=np.float64)
    out = validate_signal_array(valid)
    assert out.shape == (SIGNAL_LENGTH,)
    assert out.dtype == np.float32

    # Malformed shape (3999,)
    with pytest.raises(ValueError):
        validate_signal_array(np.zeros(3999))

    # 2D shape (1, 4000)
    with pytest.raises(ValueError):
        validate_signal_array(np.zeros((1, SIGNAL_LENGTH)))

    # Contains NaN
    nan_arr = np.zeros(SIGNAL_LENGTH)
    nan_arr[10] = np.nan
    with pytest.raises(ValueError):
        validate_signal_array(nan_arr)

    # Contains Inf
    inf_arr = np.zeros(SIGNAL_LENGTH)
    inf_arr[50] = np.inf
    with pytest.raises(ValueError):
        validate_signal_array(inf_arr)


def test_multitask_cnn_forward_shapes():
    """Verifies MultiTaskSewerCNN forward pass on (4, 1, 4000) outputs distance shape (4, 1)

    and class logits shape (4, 4).
    """
    model = MultiTaskSewerCNN(in_channels=1, num_classes=4)
    model.eval()

    batch_x = torch.randn(4, 1, SIGNAL_LENGTH)
    pred_dist, class_logits = model(batch_x)

    assert pred_dist.shape == (4, 1), f"Expected distance shape (4, 1), got {pred_dist.shape}"
    assert class_logits.shape == (4, 4), f"Expected class logits shape (4, 4), got {class_logits.shape}"


def test_mock_and_pytorch_predictors_output_contract():
    """Validates MockSewerPredictor and PyTorchSewerPredictor return valid PredictionResult

    dictionaries with probabilities summing to 1.0.
    """
    signal = np.random.randn(SIGNAL_LENGTH).astype(np.float32)

    # 1. Mock Predictor
    mock_pred = MockSewerPredictor()
    res_mock = mock_pred.predict(signal, tof_estimate_m=14.2)

    assert "distance_m" in res_mock
    assert "severity_class" in res_mock
    assert "severity_label" in res_mock
    assert "probabilities" in res_mock
    assert "tof_estimate_m" in res_mock

    assert len(res_mock["probabilities"]) == 4
    assert abs(sum(res_mock["probabilities"]) - 1.0) < 1e-5
    assert res_mock["severity_class"] in [0, 1, 2, 3]

    # 2. PyTorch Predictor (with newly initialized weights or checkpoint)
    pytorch_pred = PyTorchSewerPredictor()
    res_pytorch = pytorch_pred.predict(signal, tof_estimate_m=14.2)

    assert "distance_m" in res_pytorch
    assert "severity_class" in res_pytorch
    assert "severity_label" in res_pytorch
    assert "probabilities" in res_pytorch
    assert "tof_estimate_m" in res_pytorch

    assert len(res_pytorch["probabilities"]) == 4
    assert abs(sum(res_pytorch["probabilities"]) - 1.0) < 1e-5
    assert res_pytorch["severity_class"] in [0, 1, 2, 3]

