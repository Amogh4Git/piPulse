# DSP & PyTorch 1D-CNN Dataset & Inference Contract

This document specifies the internal acoustics, DSP pipeline, dataset artifacts, and neural network contract for the Infrasonic Sewer Clog Detection Digital Twin.

---

## 1. Waveguide Acoustic Modeling

### 1.1 Physical Parameters
- **Sampling Frequency**: $f_s = 8000\text{ Hz}$ ($\Delta t = 0.125\text{ ms}$).
- **Time Window**: $0.5\text{ s}$ ($4000\text{ samples}$).
- **Temperature-dependent sound velocity**:
  $$c(T) = 331.3 + 0.606 \cdot T \quad (\text{m/s})$$
- **Severity-dependent Blockage Ratio ($r_{\text{clog}}$)**:
  - Class 0 (`Clear`): $[0.00, 0.05]$
  - Class 1 (`Minor`): $[0.10, 0.30]$
  - Class 2 (`Moderate`): $[0.31, 0.70]$
  - Class 3 (`Severe`): $[0.71, 0.98]$
- **Acoustic Reflection Coefficient**:
  $$\Gamma = \frac{r_{\text{clog}}}{2.0 - r_{\text{clog}}}$$
- **Multi-Bounce Attenuation (Kirchhoff Boundary Layer)**:
  $$\alpha = \text{clip}\left(\frac{0.00025 \cdot \sqrt{f_{\text{carrier}}}}{\max(D / 2000.0, 0.05)}, 0.005, 0.06\right)$$
  $$G_b = \Gamma^b \cdot (0.65)^{b-1} \cdot \exp(-\alpha \cdot 2 \cdot b \cdot d)$$
  for bounces $b \in \{1, 2, 3\}$.
- **Far-end Manhole Reflection**: Echo arriving from the opposite manhole at distance $2 \cdot L_{\text{pipe}}$.
- **Urban Flow Noise Model**:
  - Colored rumble with $1/\sqrt{f}$ spectral roll-off between $5\text{--}55\text{ Hz}$ generated via `irfft`.
  - AWGN broadband noise scaled to target SNR:
    $$P_{\text{noise}} = \frac{P_{\text{signal}}}{10^{(\text{SNR}_{\text{dB}} / 10)}}$$

---

## 2. DSP Pipeline

1. **Bandpass Filtering**: 4th-order zero-phase Butterworth filter between $10\text{--}250\text{ Hz}$ using `scipy.signal.butter` and `scipy.signal.filtfilt`.
2. **Spectral Analysis**: Real FFT (`rfft`) with $N = 4000$, producing 2001 bins up to 4000 Hz.
3. **Time-of-Flight (ToF) Cross-Correlation**:
   - Cross-correlating transmitted pulse $s_{\text{tx}}(t)$ against $s_{\text{rx}}(t)$ via `scipy.signal.correlate`.
   - Identifying the primary positive reflection delay $\tau_{\text{peak}} > \tau_{\text{direct}}$.
   - Calculating distance:
     $$d_{\text{ToF}} = \frac{\tau_{\text{peak}} \cdot c(T)}{2}$$
4. **Standardization**:
   $$x_{\text{std}} = \frac{x_{\text{filtered}} - \mu}{\sigma + 10^{-8}}$$
   where $\mu$ and $\sigma$ are strictly computed from the training split.

---

## 3. Dataset Artifacts (`data/dataset.h5`)

The HDF5 archive contains:
- **Root Attributes**:
  - `signal_length`: 4000
  - `num_classes`: 4
  - `class_mapping`: JSON string of `{0: "Clear", 1: "Minor", 2: "Moderate", 3: "Severe"}`
  - `scaler_mean`: float
  - `scaler_std`: float
  - `gis_reference`: "HK_CSDI_DSD_Sewage"
- **Groups**:
  - `/train`: `X` of shape $(N_{\text{train}}, 1, 4000)$ `float32`, `y_distance` of shape $(N_{\text{train}},)$ `float32`, `y_class` of shape $(N_{\text{train}},)$ `int64`
  - `/val`: `X` of shape $(N_{\text{val}}, 1, 4000)$, `y_distance`, `y_class`
  - `/test`: `X` of shape $(N_{\text{test}}, 1, 4000)$, `y_distance`, `y_class`

Split proportions: **70% Train / 15% Validation / 15% Test** (Stratified by severity class).

---

## 4. Multi-Task 1D-CNN Architecture

- **Backbone**:
  - Block 1: `Conv1d(1, 32, kernel_size=15, padding=7)` $\to$ `BatchNorm1d` $\to$ `ReLU` $\to$ `MaxPool1d(2)`
  - Block 2: `Conv1d(32, 64, kernel_size=9, padding=4)` $\to$ `BatchNorm1d` $\to$ `ReLU` $\to$ `MaxPool1d(2)`
  - Block 3: `Conv1d(64, 128, kernel_size=5, padding=2)` $\to$ `BatchNorm1d` $\to$ `ReLU` $\to$ `MaxPool1d(2)`
  - Block 4: `Conv1d(128, 256, kernel_size=3, padding=1)` $\to$ `BatchNorm1d` $\to$ `ReLU` $\to$ `MaxPool1d(2)`
  - Global Pooling: `AdaptiveAvgPool1d(1)` $\to$ `Flatten()` $\to 256$ features.
- **Distance Head**: `Linear(256, 64) -> ReLU -> Linear(64, 1)`
- **Classification Head**: `Linear(256, 64) -> ReLU -> Linear(64, 4)`
- **Loss Function**:
  $$\mathcal{L} = \text{CrossEntropyLoss}(\hat{y}_{\text{class}}, y_{\text{class}}) + 0.5 \cdot \text{SmoothL1Loss}(\hat{d}[y_{\text{class}} > 0], d[y_{\text{class}} > 0])$$
  Clear pipes are masked out from the distance regression penalty.

---

## 5. Predictor Contract (`src/models/inference.py`)

Both `MockSewerPredictor` and `PyTorchSewerPredictor` implement:
```python
def predict(self, processed_signal: np.ndarray, tof_estimate_m: float) -> PredictionResult:
    ...
```
Output TypedDict:
```python
{
    "distance_m": float,
    "severity_class": int,       # 0, 1, 2, or 3
    "severity_label": str,       # "Clear", "Minor", "Moderate", "Severe"
    "probabilities": List[float],# Sum = 1.0
    "tof_estimate_m": float
}
```

