from pathlib import Path
import h5py
import numpy as np
import pytest

from src.contracts import SAMPLING_RATE, SIGNAL_LENGTH
from src.dsp.pipeline import estimate_tof_distance
from src.simulation.build_dataset import build_full_dataset
from src.simulation.waveguide import (
    compute_reflection_coefficient,
    generate_tx_pulse,
    inject_realistic_noise,
    simulate_pipe_signal,
)


def test_high_snr_tof_distance_recovery():
    """Verifies high-SNR (60 dB) simulated echoes recover ground-truth blockage distance

    within ±0.15 m via estimate_tof_distance().
    """
    tx_pulse = generate_tx_pulse(freq_hz=80.0, pulse_duration_sec=0.025)
    test_distances = [5.0, 12.0, 22.5]
    pipe_len = 35.0
    temp_c = 22.0

    for gt_dist in test_distances:
        raw_sig, meta = simulate_pipe_signal(
            distance_m=gt_dist,
            severity_class=2,  # Moderate clog
            pipe_length_m=pipe_len,
            diameter_mm=300,
            slope=0.015,
            pipe_id="TEST-001",
            snr_db=60.0,  # High SNR
            temp_celsius=temp_c,
            rng=np.random.default_rng(42),
        )

        est_dist = estimate_tof_distance(
            tx_pulse=tx_pulse,
            rx_signal=raw_sig,
            temp_celsius=temp_c,
            pipe_length_m=pipe_len,
        )

        assert abs(est_dist - gt_dist) <= 0.15, (
            f"Estimated ToF distance {est_dist:.3f} m deviated from ground truth {gt_dist} m by "
            f"{abs(est_dist - gt_dist):.3f} m (allowed: ±0.15 m)"
        )


def test_inject_realistic_noise_snr_accuracy():
    """Verifies inject_realistic_noise() matches target snr_db within ±0.5 dB."""
    rng = np.random.default_rng(12345)
    t = np.arange(SIGNAL_LENGTH) / SAMPLING_RATE
    clean_signal = np.sin(2.0 * np.pi * 80.0 * t).astype(np.float32)

    for target_snr in [5.0, 15.0, 25.0, 35.0]:
        noisy_signal = inject_realistic_noise(clean_signal, snr_db=target_snr, rng=rng)
        noise = noisy_signal - clean_signal

        p_signal = float(np.mean(clean_signal**2))
        p_noise = float(np.mean(noise**2))
        measured_snr = 10.0 * np.log10(p_signal / p_noise)

        assert abs(measured_snr - target_snr) <= 0.5, (
            f"Target SNR {target_snr} dB vs Measured SNR {measured_snr:.2f} dB (allowed: ±0.5 dB)"
        )


def test_reflection_coefficient_strictly_increases():
    """Confirms reflection coefficient Γ strictly increases across 0 < 1 < 2 < 3."""
    gamma_0 = compute_reflection_coefficient(0)
    gamma_1 = compute_reflection_coefficient(1)
    gamma_2 = compute_reflection_coefficient(2)
    gamma_3 = compute_reflection_coefficient(3)

    assert gamma_0 < gamma_1 < gamma_2 < gamma_3, (
        f"Expected strictly increasing reflection coefficients, got: "
        f"Clear={gamma_0:.4f}, Minor={gamma_1:.4f}, Moderate={gamma_2:.4f}, Severe={gamma_3:.4f}"
    )


def test_build_dataset_hdf5_splits_and_standardization(tmp_path):
    """Verifies build_dataset.py exports stratified 70/15/15 HDF5 splits with (N, 1, 4000)

    float32 tensors, zero NaNs, and training split standardization (mean ≈ 0, std ≈ 1).
    """
    h5_file = tmp_path / "test_dataset.h5"
    scaler_file = tmp_path / "test_scaler.json"
    meta_file = tmp_path / "test_meta.csv"
    topo_file = tmp_path / "test_topo.json"

    # Generate 40 samples (10 per class) for fast unit test verification
    build_full_dataset(
        samples_per_class=10,
        csdi_csv_path=None,
        h5_output_path=str(h5_file),
        scaler_out_path=str(scaler_file),
        csv_metadata_path=str(meta_file),
        topology_output_path=str(topo_file),
        seed=42,
    )

    assert h5_file.is_file(), "HDF5 dataset file not created"

    with h5py.File(h5_file, "r") as f:
        # Check root attributes
        assert f.attrs["signal_length"] == SIGNAL_LENGTH
        assert f.attrs["num_classes"] == 4
        assert "class_mapping" in f.attrs
        assert "scaler_mean" in f.attrs
        assert "scaler_std" in f.attrs

        # Check groups
        assert "train" in f and "val" in f and "test" in f

        x_train = f["train"]["X"][:]
        y_dist_train = f["train"]["y_distance"][:]
        y_cls_train = f["train"]["y_class"][:]

        x_val = f["val"]["X"][:]
        x_test = f["test"]["X"][:]

        total_samples = len(x_train) + len(x_val) + len(x_test)
        assert total_samples == 40

        # Verify stratified split proportions: 70% / 15% / 15%
        assert len(x_train) == 28
        assert len(x_val) == 6
        assert len(x_test) == 6

        # Verify tensor shapes and dtypes: (N, 1, 4000) float32
        assert x_train.shape == (28, 1, SIGNAL_LENGTH)
        assert x_train.dtype == np.float32
        assert y_dist_train.shape == (28,)
        assert y_dist_train.dtype == np.float32
        assert y_cls_train.shape == (28,)
        assert y_cls_train.dtype == np.int64

        assert x_val.shape == (6, 1, SIGNAL_LENGTH)
        assert x_val.dtype == np.float32
        assert x_test.shape == (6, 1, SIGNAL_LENGTH)
        assert x_test.dtype == np.float32

        # Verify zero NaNs in all splits
        assert not np.isnan(x_train).any(), "NaN detected in X_train"
        assert not np.isnan(x_val).any(), "NaN detected in X_val"
        assert not np.isnan(x_test).any(), "NaN detected in X_test"

        # Verify training split standardization: mean ≈ 0, std ≈ 1
        train_mean = float(np.mean(x_train))
        train_std = float(np.std(x_train))
        assert abs(train_mean) < 1e-4, f"X_train mean {train_mean} not near 0"
        assert abs(train_std - 1.0) < 1e-3, f"X_train std {train_std} not near 1.0"

