"""3x2 Matplotlib diagnostic comparison plot.

Visualizes raw vs filtered waveforms and frequency spectra across different clog severities.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from src.contracts import SAMPLING_RATE, SIGNAL_DURATION_SEC
from src.dsp.pipeline import bandpass_filter, compute_fft
from src.simulation.waveguide import simulate_pipe_signal


def main():
    rng = np.random.default_rng(42)
    time_ms = np.linspace(0, SIGNAL_DURATION_SEC * 1000, 4000)

    # 3 representative conditions: Clear, Minor, Severe
    scenarios = [
        {"class_id": 0, "name": "Clear Pipe (0% Blockage)", "dist_m": 0.0, "color": "#10b981"},
        {"class_id": 2, "name": "Moderate Clog (50% Area, d=15.0m)", "dist_m": 15.0, "color": "#f59e0b"},
        {"class_id": 3, "name": "Severe Clog (85% Area, d=8.5m)", "dist_m": 8.5, "color": "#ef4444"},
    ]

    fig, axes = plt.subplots(3, 2, figsize=(14, 9), constrained_layout=True)
    fig.suptitle("Infrasonic Sewer Digital Twin - Acoustic Diagnostics", fontsize=16, fontweight="bold")

    for row_idx, scen in enumerate(scenarios):
        raw_sig, meta = simulate_pipe_signal(
            distance_m=scen["dist_m"],
            severity_class=scen["class_id"],
            pipe_length_m=30.0,
            diameter_mm=300,
            slope=0.015,
            snr_db=18.0,
            temp_celsius=20.0,
            rng=rng,
        )
        filtered_sig = bandpass_filter(raw_sig)
        freqs, mags = compute_fft(filtered_sig)

        # Plot 1: Waveforms (Time Domain)
        ax_time = axes[row_idx, 0]
        ax_time.plot(time_ms, raw_sig, color="gray", alpha=0.5, label="Raw (+Urban Rumble)")
        ax_time.plot(time_ms, filtered_sig, color=scen["color"], label="Filtered (10-250 Hz)")
        ax_time.set_title(f"{scen['name']} - Time Domain", fontsize=11, fontweight="semibold")
        ax_time.set_xlabel("Time (ms)")
        ax_time.set_ylabel("Amplitude")
        ax_time.set_xlim(0, 500)
        ax_time.grid(True, linestyle="--", alpha=0.4)
        ax_time.legend(loc="upper right", fontsize=9)

        # Plot 2: Frequency Spectrum (FFT)
        ax_fft = axes[row_idx, 1]
        fft_mask = freqs <= 320.0
        ax_fft.plot(freqs[fft_mask], mags[fft_mask], color=scen["color"], lw=1.5, label="Spectrum")
        # Highlight 60-120 Hz excitation band
        ax_fft.axvspan(60, 120, color="blue", alpha=0.15, label="Excitation Band (60-120 Hz)")
        ax_fft.set_title(f"{scen['name']} - Infrasonic Spectrum", fontsize=11, fontweight="semibold")
        ax_fft.set_xlabel("Frequency (Hz)")
        ax_fft.set_ylabel("Magnitude")
        ax_fft.set_xlim(0, 320)
        ax_fft.grid(True, linestyle="--", alpha=0.4)
        ax_fft.legend(loc="upper right", fontsize=9)

    out_path = Path("inspection_diagnostics.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Diagnostic comparison plot saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
