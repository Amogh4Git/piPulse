# Infrasonic Sewer Clog Detection Digital Twin

> **AI-Powered Acoustic Digital Twin for Sewage Pipe Blockage Localization & Severity Classification**  
> *Parameterized by the Hong Kong Common Spatial Data Infrastructure (CSDI) Drainage Services Department (DSD) Sewage Network.*

[![CI Test Suite](https://github.com/infrasonic-digital-twin/ci/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18+-61dafb.svg)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/TailwindCSS-3.4+-38bdf8.svg)](https://tailwindcss.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 1. System Overview

Urban sewer networks frequently experience blockages caused by silt sedimentation, grease deposition, and fatbergs. Conventional CCTV inspection requires costly robot deployment and dewatering. This Digital Twin introduces an **acoustic/infrasonic wave propagation inspection system**:

- **1D Acoustic Waveguide Simulation**: Emits an infrasonic sine pulse ($60\text{--}120\text{ Hz}$, nominal $80\text{ Hz}$) at the upstream manhole and synthesizes time-domain microphone response signals ($f_s = 8000\text{ Hz}$, $N = 4000\text{ samples}$, $0.5\text{ s}$ window).
- **Physical Modeling**: Integrates Kirchhoff visco-thermal damping, temperature-dependent sound velocity, multi-bounce echoes ($b = 1..3$), far-end manhole reflection, and colored urban traffic/wastewater turbulence rumble ($5\text{--}55\text{ Hz}$ via $1/\sqrt{f}$ roll-off).
- **DSP Feature Extraction**: Zero-phase Butterworth bandpass filtering ($10\text{--}250\text{ Hz}$), FFT spectrum extraction, and classical cross-correlation Time-of-Flight (ToF) distance estimation with sub-sample parabolic interpolation.
- **Multi-Task 1D-CNN (PyTorch)**: A 4-block Conv1d architecture that simultaneously predicts:
  1. **Continuous Blockage Distance** (Regression Head, target $\text{MAE} < 0.8\text{ m}$).
  2. **4-Class Severity Category** (Classification Head: `Clear`, `Minor`, `Moderate`, `Severe`, target $\text{Macro F1} > 92\%$).
- **Full-Stack Digital Twin Dashboard**: High-performance FastAPI backend paired with a React + Tailwind CSS frontend featuring interactive Hong Kong Wan Chai CSDI topological GIS mapping, longitudinal pipe bore schematics, and 60 FPS real-time diagnostic plots.

---

## 2. Architecture & Pipeline

```
                                      +------------------------------------+
                                      |     HK CSDI DSD GIS Pipe Data      |
                                      |   (Diameter, Length, Invert Slope)  |
                                      +-----------------+------------------+
                                                        |
                                                        v
+--------------------------------------------------------------------------------------------------------+
| 1D Acoustic Waveguide Simulation Engine (src/simulation/waveguide.py)                                 |
|   - Transmit Pulse: Hanning-windowed carrier (80 Hz, 25 ms)                                            |
|   - Sound Speed: c(T) = 331.3 + 0.606 * T m/s                                                          |
|   - Kirchhoff Boundary Damping: alpha = clip(0.00025 * sqrt(f) / max(D/2000, 0.05), 0.005, 0.06)      |
|   - Clog Reflection Coeff: Gamma = r_clog / (2.0 - r_clog)                                             |
|   - Multi-Bounce Echoes: G_b = Gamma^b * 0.65^(b-1) * exp(-alpha * 2 * b * d)                         |
|   - Noise Injection: Broadband AWGN + Colored Urban Flow Rumble (5-55 Hz via irfft)                    |
+---------------------------------------------------+----------------------------------------------------+
                                                    | (Batch, 4000) Raw Audio Tensor
                                                    v
+--------------------------------------------------------------------------------------------------------+
| Infrasonic DSP Pipeline (src/dsp/pipeline.py)                                                          |
|   - Zero-phase Butterworth Bandpass Filter: 10 - 250 Hz (scipy.signal.filtfilt)                       |
|   - Real Fast Fourier Transform (rfft): 2001 frequency bins                                            |
|   - Classical Time-of-Flight (ToF): Cross-correlation peak lag with parabolic sub-sample refinement   |
|   - Leakage-Free Standardization: (x_filtered - mean_train) / std_train                               |
+---------------------------------------------------+----------------------------------------------------+
                                                    | (Batch, 1, 4000) Standardized Tensor
                                                    v
+--------------------------------------------------------------------------------------------------------+
| Multi-Task 1D-CNN (src/models/multitask_cnn.py)                                                        |
|   - Backbone: 4x [Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d] (Channels: 1 -> 32 -> 64 -> 128 -> 256) |
|   - Pooling: AdaptiveAvgPool1d(1) -> Flatten()                                                        |
|   - Dual Heads:                                                                                        |
|       * Distance Regression Head: Linear(256, 64) -> ReLU -> Linear(64, 1)                           |
|       * Severity Classification Head: Linear(256, 64) -> ReLU -> Linear(64, 4)                        |
+---------------------------------------------------+----------------------------------------------------+
                                                    |
                         +--------------------------+--------------------------+
                         |                                                     |
                         v                                                     v
          +------------------------------+                      +------------------------------+
          |      FastAPI REST API        |                      |       React + Vite UI        |
          |     (src/api/server.py)      |                      |         (frontend/)          |
          |  * GET  /api/network         | <==================> |  * Interactive CSDI SVG Map  |
          |  * POST /api/simulate        |                      |  * Longitudinal Section View |
          |  * GET  /api/health          |                      |  * Dual 60fps Wave/FFT Plots |
          +------------------------------+                      +------------------------------+
```

---

## 3. Mathematical & Physics Foundations

### 3.1 Speed of Sound in Air
$$c(T) = 331.3 + 0.606 \cdot T \quad (\text{m/s})$$

### 3.2 Acoustic Reflection Coefficient ($\Gamma$)
Based on cross-sectional area blockage ratio $r_{\text{clog}} \in [0.0, 1.0)$:
$$\Gamma = \frac{r_{\text{clog}}}{2.0 - r_{\text{clog}}}$$

| Clog Severity Class | Area Blockage Ratio ($r_{\text{clog}}$) | Reflection Coefficient ($\Gamma$) |
| :--- | :--- | :--- |
| **0: Clear** | $0.00\text{--}0.05$ | $\sim 0.0101$ |
| **1: Minor** | $0.10\text{--}0.30$ | $\sim 0.1111$ |
| **2: Moderate** | $0.31\text{--}0.70$ | $\sim 0.3378$ |
| **3: Severe** | $0.71\text{--}0.98$ | $\sim 0.7316$ |

### 3.3 Kirchhoff Boundary Layer Waveguide Damping
$$\alpha = \text{clip}\left(\frac{0.00025 \cdot \sqrt{f_{\text{carrier}}}}{\max(D / 2000.0, 0.05)}, 0.005, 0.06\right) \quad (\text{Np/m})$$
Narrower pipes induce stronger viscous friction, causing higher high-frequency attenuation.

### 3.4 Multi-Bounce Reverberation Echoes
For bounce $b \in \{1, 2, 3\}$ at round-trip distance $2 \cdot b \cdot d$:
$$G_b = \Gamma^b \cdot (0.65)^{b-1} \cdot \exp(-\alpha \cdot 2 \cdot b \cdot d)$$

### 3.5 Noise Power Model
$$P_{\text{noise}} = \frac{P_{\text{signal}}}{10^{(\text{SNR}_{\text{dB}} / 10)}}$$
Acoustic noise is formed by blending broadband Gaussian noise (AWGN) and colored urban wastewater rumble ($1/\sqrt{f}$ spectral power decay across $5\text{--}55\text{ Hz}$).

### 3.6 Multi-Task Loss Objective
$$\mathcal{L} = \mathcal{L}_{\text{CE}}(\hat{y}_{\text{class}}, y_{\text{class}}) + 0.5 \cdot \mathcal{L}_{\text{SmoothL1}}(\hat{d}[y_{\text{class}} > 0], d[y_{\text{class}} > 0])$$
Clear pipes are masked out from the distance regression penalty.

---

## 4. Repository Structure

```
.
├── .github/
│   └── workflows/
│       └── ci.yml                     # Automated pytest runner on push & PRs
├── data/
│   ├── raw/
│   │   └── .gitkeep                   # Hong Kong CSDI DSD CSV placement
│   ├── dataset.h5                     # 2,000-sample gzip-compressed HDF5 dataset
│   ├── sample_dataset.h5              # Lightweight 40-sample dataset
│   ├── scaler_stats.json              # Leakage-free Z-score scaler parameters
│   ├── dataset_metadata.csv           # Waveform simulation metadata
│   └── network_topology.json          # HK CSDI Wan Chai manhole-pipe topology
├── docs/
│   ├── HANDOFF_FRONTEND_BACKEND.md    # REST JSON & TypeScript interface specification
│   └── HANDOFF_MEMBER2.md             # DSP & PyTorch 1D-CNN dataset contract
├── frontend/                          # React + Vite + TypeScript application
│   ├── index.html
│   ├── package.json
│   ├── tailwind.config.js
│   ├── tsconfig.json
│   ├── vite.config.ts
│   └── src/
│       ├── types/
│       │   └── digitalTwin.ts         # TypeScript schemas matching FastAPI models
│       ├── api/
│       │   └── client.ts              # HTTP client for /api/network & /api/simulate
│       ├── components/
│       │   ├── NetworkMap.tsx         # Interactive HK CSDI topology map (SVG)
│       │   ├── ControlPanel.tsx       # Severity, distance ratio, SNR & temp sliders
│       │   ├── PipeCrossSection.tsx   # Longitudinal pipe bore schematic & markers
│       │   ├── DiagnosticCards.tsx    # 1D-CNN vs ToF vs Ground Truth KPI cards
│       │   ├── WaveformChart.tsx      # Dual-series time domain plot (0–500 ms)
│       │   └── FftChart.tsx           # Infrasonic FFT magnitude plot (0–318 Hz)
│       ├── App.tsx                    # Digital Twin dashboard orchestrator
│       └── main.tsx
├── scripts/
│   ├── make_sample_h5.py              # Lightweight 40-sample dataset generator
│   └── inspect_simulation.py          # 3x2 Matplotlib diagnostic comparison plot
├── src/
│   ├── __init__.py
│   ├── contracts.py                   # Shared constants, TypedDicts & validators
│   ├── logger.py                      # Centralized stdout & app.log file logger
│   ├── dsp/
│   │   ├── __init__.py
│   │   └── pipeline.py                # Butterworth filter, FFT, ToF & model preprocessor
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── csdi_loader.py             # HK CSDI GIS parser & Kirchhoff attenuation
│   │   ├── waveguide.py               # 1D plane-wave acoustic physics simulation engine
│   │   ├── build_dataset.py           # 70/15/15 stratified HDF5 dataset builder
│   │   └── data_provider.py           # SimulationDataProvider bridge
│   ├── models/
│   │   ├── __init__.py
│   │   ├── multitask_cnn.py           # MultiTaskSewerCNN (Conv1d backbone + dual heads)
│   │   ├── train.py                   # SewerH5Dataset lazy loader & training loop
│   │   └── inference.py               # PyTorchSewerPredictor & MockSewerPredictor
│   └── api/
│       ├── __init__.py
│       └── server.py                  # FastAPI server with CORS & downsampled endpoints
├── tests/
│   ├── __init__.py
│   ├── test_simulation.py             # High-SNR ToF recovery, SNR accuracy & splits
│   ├── test_integration.py            # Array validators, tensor shapes & predictor contracts
│   └── test_api.py                    # TestClient verification of /api/network & /api/simulate
├── weights/
│   └── best_model.pt                  # Trained PyTorch checkpoint
├── requirements.txt                   # Core Python dependencies
└── README.md
```

---

## 5. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Simulation & Scientific** | Python 3.10+, `numpy>=1.26.0`, `scipy>=1.11.0`, `pandas>=2.1.0`, `h5py>=3.10.0`, `matplotlib>=3.8.0` |
| **Machine Learning** | PyTorch (`torch>=2.1.0`), `scikit-learn>=1.3.0` |
| **REST API & Testing** | `fastapi>=0.110.0`, `uvicorn>=0.27.0`, `pydantic>=2.6.0`, `pytest>=7.4.0`, `httpx>=0.27.0` |
| **Frontend Application** | React 18, TypeScript, Vite, Tailwind CSS, Lucide Icons, Recharts |
| **Data Formats** | HDF5 (`.h5`), JSON, CSV (Strict Non-Goal: No relational SQL databases) |

---

## 6. Installation & Quickstart

### 6.1 Prerequisites
- Python 3.10+ (Tested through 3.14)
- Node.js 18+ and npm

### 6.2 Python Backend Setup
```bash
# Clone the repository
git clone https://github.com/your-username/infrasonic-sewer-digital-twin.git
cd infrasonic-sewer-digital-twin

# Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 6.3 Frontend Setup
```bash
cd frontend
npm install
npm run build
cd ..
```

---

## 7. Running the System

### 7.1 Start the FastAPI Backend Server
```bash
python -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive Swagger Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health Check: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)

### 7.2 Start the React Frontend Dashboard
In a separate terminal:
```bash
cd frontend
npm run dev
```
Open [http://localhost:5173](http://localhost:5173) in your web browser.

---

## 8. Dataset Generation & Model Training

### 8.1 Generate Dataset
```bash
# Generate lightweight 40-sample dataset (10/class) for rapid validation:
python scripts/make_sample_h5.py

# Generate full 2,000-sample balanced dataset:
python -c "from src.simulation.build_dataset import build_full_dataset; build_full_dataset(samples_per_class=500)"
```

### 8.2 Train the Multi-Task 1D-CNN
```bash
python src/models/train.py
```
Checkpoints will be saved to `weights/best_model.pt`.

### 8.3 Generate Diagnostic Acoustic Plot
```bash
python scripts/inspect_simulation.py
```
Outputs `inspection_diagnostics.png` showing a 3x2 matrix of raw vs. filtered waveforms and infrasonic frequency spectra across Clear, Moderate, and Severe blockage conditions.

---

## 9. Verification & Automated Test Suite

Execute the complete automated test suite with verbose logging:

```bash
pytest -v
```

### Test Coverage Highlights:
1. `tests/test_simulation.py`:
   - Verifies high-SNR ($60\text{ dB}$) echoes recover blockage distance within $\pm 0.15\text{ m}$ via `estimate_tof_distance()`.
   - Asserts `inject_realistic_noise()` matches target SNR within $\pm 0.5\text{ dB}$.
   - Confirms reflection coefficient $\Gamma$ strictly increases across $0 < 1 < 2 < 3$.
   - Validates stratified 70/15/15 HDF5 dataset creation, zero NaNs, and standardization ($\mu \approx 0, \sigma \approx 1$).
2. `tests/test_integration.py`:
   - Asserts `validate_signal_array()` rejects malformed shapes and NaNs/Infs.
   - Verifies `MultiTaskSewerCNN` forward pass on `(4, 1, 4000)` produces distance shape `(4, 1)` and class logits shape `(4, 4)`.
   - Validates `MockSewerPredictor` and `PyTorchSewerPredictor` return normalized probability distributions summing to $1.0$.
3. `tests/test_api.py`:
   - Uses `TestClient` to assert `GET /api/network` returns valid manholes and pipes.
   - Asserts `POST /api/simulate` returns 200 OK with 800-element waveform downsamplings and 160-element FFT frequency slices.

---

## 10. REST API Specification

### 10.1 `GET /api/network`
Retrieves the Hong Kong CSDI DSD manhole-pipe topology network graph.

**Query Parameters:**
- `max_segments` (int, default `250`): Maximum number of pipe segments to return.

**Response (200 OK):**
```json
{
  "network_name": "HK_CSDI_Wan_Chai_Sewage_Subnetwork",
  "node_count": 45,
  "pipe_count": 75,
  "nodes": [
    {
      "manhole_id": "MH-001",
      "lat": 22.2783,
      "lon": 114.1747
    }
  ],
  "pipes": [
    {
      "pipe_id": "P-001",
      "from_manhole": "MH-001",
      "to_manhole": "MH-002",
      "length_m": 24.5,
      "diameter_mm": 300,
      "slope": 0.015,
      "start_coords": [22.2783, 114.1747],
      "end_coords": [22.2787, 114.1751]
    }
  ]
}
```

### 10.2 `POST /api/simulate`
Executes physical waveguide simulation and runs dual AI + DSP inference.

**Request Body:**
```json
{
  "pipe_id": "P-001",
  "severity_class": 2,
  "distance_ratio": 0.45,
  "snr_db": 18.0,
  "temp_celsius": 22.0
}
```

**Response (200 OK):**
```json
{
  "pipe_info": { ... },
  "ground_truth": {
    "pipe_id": "P-001",
    "severity_class": 2,
    "severity_label": "Moderate",
    "distance_m": 11.025,
    "snr_db": 18.0,
    "temp_celsius": 22.0,
    "speed_of_sound_mps": 344.63
  },
  "prediction": {
    "distance_m": 10.98,
    "severity_class": 2,
    "severity_label": "Moderate",
    "probabilities": [0.01, 0.04, 0.92, 0.03],
    "tof_estimate_m": 11.05
  },
  "charts": {
    "raw_waveform": [ ...800 floats... ],
    "filtered_waveform": [ ...800 floats... ],
    "fft_freqs": [ ...160 floats... ],
    "fft_magnitudes": [ ...160 floats... ],
    "classical_tof_m": 11.05
  }
}
```

---


## 11. License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

