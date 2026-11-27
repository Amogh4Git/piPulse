import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.contracts import (
    CLOG_CLASSES,
    NUM_CLASSES,
    SAMPLING_RATE,
    SIGNAL_LENGTH,
    validate_signal_array,
)
from src.dsp.pipeline import bandpass_filter
from src.logger import get_logger
from src.simulation.csdi_loader import export_network_topology_for_ui, load_csdi_pipe_catalog
from src.simulation.waveguide import simulate_pipe_signal

logger = get_logger("build_dataset")


def generate_raw_corpus(
    samples_per_class: int = 1000,
    csdi_csv_path: Optional[str] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]], pd.DataFrame]:
    """Generates balanced synthetic waveforms sampled from HK CSDI sewage records.

    y_distance = 0.0 for Clear pipes (class 0)
    y_distance in [1.0, pipe_length_m - 1.0] for clogged pipes (classes 1, 2, 3)
    """
    rng = np.random.default_rng(seed)
    pipe_df = load_csdi_pipe_catalog(csdi_csv_path)

    total_samples = samples_per_class * NUM_CLASSES
    X_raw = np.zeros((total_samples, SIGNAL_LENGTH), dtype=np.float32)
    y_dist = np.zeros((total_samples,), dtype=np.float32)
    y_cls = np.zeros((total_samples,), dtype=np.int64)
    metadata_list: List[Dict[str, Any]] = []

    curr_idx = 0
    n_pipes = len(pipe_df)

    for severity in range(NUM_CLASSES):
        for _ in range(samples_per_class):
            pipe_row = pipe_df.iloc[rng.integers(0, n_pipes)]
            pipe_id = str(pipe_row["pipe_id"])
            pipe_len = float(pipe_row["length_m"])
            diameter = float(pipe_row["diameter_mm"])
            slope = float(pipe_row["slope"])

            # Snr range 5 dB to 30 dB
            snr_db = float(rng.uniform(5.0, 30.0))
            # Temp range 15 to 30 °C
            temp_c = float(rng.uniform(15.0, 30.0))

            if severity == 0:
                dist_m = 0.0
            else:
                # [1.0, pipe_length_m - 1.0]
                min_d = min(1.0, pipe_len * 0.1)
                max_d = max(pipe_len - 1.0, pipe_len * 0.9)
                dist_m = float(rng.uniform(min_d, max_d))

            signal, meta = simulate_pipe_signal(
                distance_m=dist_m,
                severity_class=severity,
                pipe_length_m=pipe_len,
                diameter_mm=diameter,
                slope=slope,
                pipe_id=pipe_id,
                snr_db=snr_db,
                temp_celsius=temp_c,
                rng=rng,
            )

            X_raw[curr_idx] = signal
            y_dist[curr_idx] = dist_m
            y_cls[curr_idx] = severity
            meta["sample_index"] = curr_idx
            metadata_list.append(meta)
            curr_idx += 1

    logger.info(f"Generated raw corpus with {total_samples} samples ({samples_per_class} per class).")
    return X_raw, y_dist, y_cls, metadata_list, pipe_df


def split_and_standardize(
    X_raw: np.ndarray,
    y_dist: np.ndarray,
    y_cls: np.ndarray,
    metadata_list: List[Dict[str, Any]],
    scaler_out_path: str = "data/scaler_stats.json",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], float, float]:
    """Performs stratified 70% / 15% / 15% Train/Val/Test splitting, bandpass filters signals,

    and computes scalar mean and std strictly on X_train.
    """
    # First, filter all signals through 10-250 Hz zero-phase Butterworth filter
    num_samples = len(X_raw)
    X_filtered = np.zeros_like(X_raw, dtype=np.float32)
    for i in range(num_samples):
        X_filtered[i] = bandpass_filter(X_raw[i])

    indices = np.arange(num_samples)

    # Stratified split: Train vs Temp (Val + Test)
    temp_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_ratio,
        stratify=y_cls,
        random_state=seed,
    )

    # Temp split into Val and Test
    val_rel_ratio = val_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(1.0 - val_rel_ratio),
        stratify=y_cls[temp_idx],
        random_state=seed,
    )

    # Compute scalar mean and std strictly on X_train to avoid data leakage
    X_train_filtered = X_filtered[train_idx]
    scaler_mean = float(np.mean(X_train_filtered))
    scaler_std = float(np.std(X_train_filtered))
    if abs(scaler_std) < 1e-8:
        scaler_std = 1.0

    # Save scaler stats
    scaler_stats = {"scaler_mean": scaler_mean, "scaler_std": scaler_std}
    out_scaler = Path(scaler_out_path)
    out_scaler.parent.mkdir(parents=True, exist_ok=True)
    with open(out_scaler, "w", encoding="utf-8") as f:
        json.dump(scaler_stats, f, indent=2)

    # Standardize splits and reshape to (N, 1, 4000) float32
    splits: Dict[str, Dict[str, np.ndarray]] = {}
    for name, idxs in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        X_norm = (X_filtered[idxs] - scaler_mean) / scaler_std
        # Check for NaNs
        if np.isnan(X_norm).any():
            raise ValueError(f"NaNs detected in split {name} after standardization")

        X_reshaped = X_norm[:, np.newaxis, :].astype(np.float32)
        splits[name] = {
            "X": X_reshaped,
            "y_distance": y_dist[idxs].astype(np.float32),
            "y_class": y_cls[idxs].astype(np.int64),
        }
        # Annotate metadata split
        for i in idxs:
            metadata_list[i]["split"] = name

    logger.info(
        f"Splits prepared: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}. "
        f"Scaler: mean={scaler_mean:.6f}, std={scaler_std:.6f}"
    )
    return splits, scaler_mean, scaler_std


def export_artifacts(
    splits: Dict[str, Dict[str, np.ndarray]],
    scaler_mean: float,
    scaler_std: float,
    metadata_list: List[Dict[str, Any]],
    pipe_df: pd.DataFrame,
    h5_output_path: str = "data/dataset.h5",
    csv_metadata_path: str = "data/dataset_metadata.csv",
    topology_output_path: str = "data/network_topology.json",
) -> None:
    """Writes gzip-compressed data/dataset.h5 with root attributes and groups train/val/test,

    plus data/dataset_metadata.csv and data/network_topology.json.
    """
    out_h5 = Path(h5_output_path)
    out_h5.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(out_h5, "w") as h5f:
        # Root attributes
        h5f.attrs["signal_length"] = SIGNAL_LENGTH
        h5f.attrs["num_classes"] = NUM_CLASSES
        h5f.attrs["class_mapping"] = json.dumps(CLOG_CLASSES)
        h5f.attrs["scaler_mean"] = float(scaler_mean)
        h5f.attrs["scaler_std"] = float(scaler_std)
        h5f.attrs["gis_reference"] = "HK_CSDI_DSD_Sewage"

        for split_name, data_dict in splits.items():
            grp = h5f.create_group(split_name)
            grp.create_dataset(
                "X",
                data=data_dict["X"],
                compression="gzip",
                compression_opts=4,
                dtype="float32",
            )
            grp.create_dataset(
                "y_distance",
                data=data_dict["y_distance"],
                compression="gzip",
                compression_opts=4,
                dtype="float32",
            )
            grp.create_dataset(
                "y_class",
                data=data_dict["y_class"],
                compression="gzip",
                compression_opts=4,
                dtype="int64",
            )

    # Write metadata CSV
    meta_df = pd.DataFrame(metadata_list)
    meta_out = Path(csv_metadata_path)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_df.to_csv(meta_out, index=False)

    # Write network topology
    export_network_topology_for_ui(pipe_df, output_path=topology_output_path)
    logger.info(f"Exported HDF5 dataset to {h5_output_path} and metadata to {csv_metadata_path}")


def build_full_dataset(
    samples_per_class: int = 1000,
    csdi_csv_path: Optional[str] = None,
    h5_output_path: str = "data/dataset.h5",
    scaler_out_path: str = "data/scaler_stats.json",
    csv_metadata_path: str = "data/dataset_metadata.csv",
    topology_output_path: str = "data/network_topology.json",
    seed: int = 42,
) -> None:
    """End-to-end dataset generation pipeline."""
    X_raw, y_dist, y_cls, meta_list, pipe_df = generate_raw_corpus(
        samples_per_class=samples_per_class,
        csdi_csv_path=csdi_csv_path,
        seed=seed,
    )
    splits, scaler_mean, scaler_std = split_and_standardize(
        X_raw,
        y_dist,
        y_cls,
        meta_list,
        scaler_out_path=scaler_out_path,
        seed=seed,
    )
    export_artifacts(
        splits,
        scaler_mean,
        scaler_std,
        meta_list,
        pipe_df,
        h5_output_path=h5_output_path,
        csv_metadata_path=csv_metadata_path,
        topology_output_path=topology_output_path,
    )


if __name__ == "__main__":
    build_full_dataset()

