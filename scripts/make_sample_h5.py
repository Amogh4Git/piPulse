"""Generates lightweight 40-sample sample_dataset.h5 for rapid testing and CI."""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.build_dataset import build_full_dataset


def main():
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Generating 40-sample test dataset (10 samples/class)...")
    build_full_dataset(
        samples_per_class=10,
        csdi_csv_path=None,
        h5_output_path="data/sample_dataset.h5",
        scaler_out_path="data/scaler_stats.json",
        csv_metadata_path="data/dataset_metadata.csv",
        topology_output_path="data/network_topology.json",
        seed=42,
    )
    print("Done! Artifacts created:")
    print(" - data/sample_dataset.h5")
    print(" - data/scaler_stats.json")
    print(" - data/dataset_metadata.csv")
    print(" - data/network_topology.json")


if __name__ == "__main__":
    main()
