import json
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd

from src.contracts import CLOG_CLASSES, SIGNAL_LENGTH
from src.dsp.pipeline import bandpass_filter, compute_fft, estimate_tof_distance, preprocess_for_model
from src.simulation.csdi_loader import export_network_topology_for_ui, load_csdi_pipe_catalog
from src.simulation.waveguide import generate_tx_pulse, simulate_pipe_signal


class SimulationDataProvider:
    """Manages CSDI network topology caching and live single-pipe acoustic simulation for the dashboard."""

    def __init__(
        self,
        csdi_csv_path: Optional[str] = None,
        topology_json_path: str = "data/network_topology.json",
        scaler_stats_path: str = "data/scaler_stats.json",
    ):
        self.csdi_csv_path = csdi_csv_path
        self.topology_json_path = topology_json_path
        self.scaler_stats_path = scaler_stats_path
        self.pipe_df: pd.DataFrame = load_csdi_pipe_catalog(self.csdi_csv_path)

        # Cache or initialize topology JSON
        if Path(self.topology_json_path).is_file():
            with open(self.topology_json_path, "r", encoding="utf-8") as f:
                self.topology_cache = json.load(f)
        else:
            self.topology_cache = export_network_topology_for_ui(
                self.pipe_df,
                output_path=self.topology_json_path,
            )

        # Scaler stats for normalization
        self.scaler_mean = 0.0
        self.scaler_std = 1.0
        self._load_scaler_stats()

    def _load_scaler_stats(self) -> None:
        if Path(self.scaler_stats_path).is_file():
            try:
                with open(self.scaler_stats_path, "r", encoding="utf-8") as f:
                    stats = json.load(f)
                    self.scaler_mean = float(stats.get("scaler_mean", 0.0))
                    self.scaler_std = float(stats.get("scaler_std", 1.0))
            except Exception:
                self.scaler_mean = 0.0
                self.scaler_std = 1.0

    def get_network_graph(self, max_segments: int = 250) -> Dict[str, Any]:
        """Returns the HK CSDI manhole-pipe topology JSON matching NetworkTopologyResponse."""
        if not self.topology_cache:
            self.topology_cache = export_network_topology_for_ui(
                self.pipe_df,
                output_path=self.topology_json_path,
                max_segments=max_segments,
            )
        pipes = self.topology_cache.get("pipes", [])[:max_segments]
        return {
            "network_name": self.topology_cache.get("network_name", "HK_CSDI_Wan_Chai_Sewage_Subnetwork"),
            "node_count": self.topology_cache.get("node_count", 0),
            "pipe_count": len(pipes),
            "nodes": self.topology_cache.get("nodes", []),
            "pipes": pipes,
        }

    def simulate_pipe_for_dashboard(
        self,
        pipe_id: str,
        severity_class: int,
        distance_ratio: float,
        snr_db: float,
        temp_celsius: float,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Simulates pipe acoustics and returns pipe_info, ground_truth, ui_signals, and cnn_input_tensor."""
        # Locate pipe metadata
        matching = self.pipe_df[self.pipe_df["pipe_id"] == pipe_id]
        if not matching.empty:
            p_row = matching.iloc[0]
        else:
            p_row = self.pipe_df.iloc[0]

        pipe_len = float(p_row["length_m"])
        diameter_mm = float(p_row["diameter_mm"])
        slope = float(p_row["slope"])
        start_coords = list(p_row["start_coords"])
        end_coords = list(p_row["end_coords"])

        pipe_info = {
            "pipe_id": str(p_row["pipe_id"]),
            "from_manhole": str(p_row["from_manhole"]),
            "to_manhole": str(p_row["to_manhole"]),
            "length_m": pipe_len,
            "diameter_mm": int(diameter_mm),
            "slope": slope,
            "start_coords": [float(start_coords[0]), float(start_coords[1])],
            "end_coords": [float(end_coords[0]), float(end_coords[1])],
        }

        # Calculate ground truth distance
        if severity_class == 0:
            gt_dist = 0.0
        else:
            clamped_ratio = float(np.clip(distance_ratio, 0.05, 0.95))
            gt_dist = float(round(pipe_len * clamped_ratio, 3))

        rng = np.random.default_rng(seed if seed is not None else 42)

        # Synthesize raw waveguide waveform
        raw_signal, meta = simulate_pipe_signal(
            distance_m=gt_dist,
            severity_class=severity_class,
            pipe_length_m=pipe_len,
            diameter_mm=diameter_mm,
            slope=slope,
            pipe_id=pipe_info["pipe_id"],
            snr_db=snr_db,
            temp_celsius=temp_celsius,
            rng=rng,
        )

        # DSP analysis
        filtered_signal = bandpass_filter(raw_signal)
        freqs, mags = compute_fft(filtered_signal)

        # Classical ToF distance estimation
        tx_pulse = generate_tx_pulse(freq_hz=80.0, pulse_duration_sec=0.025)
        classical_tof = estimate_tof_distance(
            tx_pulse=tx_pulse,
            rx_signal=raw_signal,
            temp_celsius=temp_celsius,
            pipe_length_m=pipe_len,
        )
        if severity_class == 0:
            classical_tof = 0.0

        # Downsample signals for 60fps browser UI
        # raw_waveform: [::5] -> 800 samples (0-500 ms, dt = 0.625 ms)
        # filtered_waveform: [::5] -> 800 samples
        # fft_freqs / fft_magnitudes: [:160] -> 160 bins (0-318 Hz)
        raw_ui = [float(x) for x in raw_signal[::5]]
        filtered_ui = [float(x) for x in filtered_signal[::5]]
        freqs_ui = [float(f) for f in freqs[:160]]
        mags_ui = [float(m) for m in mags[:160]]

        # Prepare 1D-CNN input tensor (1, 4000) float32
        cnn_tensor = preprocess_for_model(
            raw_signal,
            mean=self.scaler_mean,
            std=self.scaler_std,
        )

        ground_truth = {
            "pipe_id": pipe_info["pipe_id"],
            "severity_class": int(severity_class),
            "severity_label": CLOG_CLASSES.get(severity_class, "Unknown"),
            "distance_m": float(round(gt_dist, 3)),
            "snr_db": float(snr_db),
            "temp_celsius": float(temp_celsius),
            "speed_of_sound_mps": float(meta.get("speed_of_sound_mps", 343.4)),
            "clog_ratio": meta.get("clog_ratio", 0.0),
        }

        ui_signals = {
            "raw_waveform": raw_ui,
            "filtered_waveform": filtered_ui,
            "fft_freqs": freqs_ui,
            "fft_magnitudes": mags_ui,
            "classical_tof_m": float(round(classical_tof, 3)),
        }

        return {
            "pipe_info": pipe_info,
            "ground_truth": ground_truth,
            "ui_signals": ui_signals,
            "cnn_input_tensor": cnn_tensor,
        }

