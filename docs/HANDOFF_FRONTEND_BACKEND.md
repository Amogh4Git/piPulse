# REST JSON & TypeScript Interface Specification

This document details the interface contracts between the FastAPI backend service and the React/TypeScript frontend for the Infrasonic Sewer Clog Detection Digital Twin.

---

## 1. Endpoints

### 1.1 `GET /api/network`
Retrieves the GIS-derived Hong Kong Common Spatial Data Infrastructure (CSDI) sewage pipe network topology graph.

- **Query Parameters**:
  - `max_segments` (optional, default `250`): Maximum number of pipe segments to return.

- **Response Schema (`NetworkTopologyResponse`)**:
  ```json
  {
    "network_name": "HK_CSDI_Wan_Chai_Sewage_Subnetwork",
    "node_count": 45,
    "pipe_count": 62,
    "nodes": [
      {
        "manhole_id": "MH-001",
        "lat": 22.2783,
        "lon": 114.1747
      }
    ],
    "pipes": [
      {
        "pipe_id": "P-101",
        "from_manhole": "MH-001",
        "to_manhole": "MH-002",
        "length_m": 24.5,
        "diameter_mm": 300,
        "slope": 0.012,
        "start_coords": [22.2783, 114.1747],
        "end_coords": [22.2787, 114.1751]
      }
    ]
  }
  ```

---

### 1.2 `POST /api/simulate`
Simulates 1D acoustic waveguide propagation through a chosen pipe segment under specified clog severity, distance, SNR, and ambient temperature, then runs multi-task AI and classical DSP inference.

- **Request Schema (`SimulateRequest`)**:
  ```json
  {
    "pipe_id": "P-101",
    "severity_class": 2,
    "distance_ratio": 0.45,
    "snr_db": 15.0,
    "temp_celsius": 22.0
  }
  ```
  - `pipe_id` (`string`): Target pipe identifier from `/api/network`.
  - `severity_class` (`int`: 0 = Clear, 1 = Minor, 2 = Moderate, 3 = Severe).
  - `distance_ratio` (`float`: 0.05 - 0.95): Relative position along pipe length where blockage occurs.
  - `snr_db` (`float`: 0.0 - 30.0 dB): Acoustic signal-to-noise ratio.
  - `temp_celsius` (`float`: 10.0 - 32.0 °C): In-pipe ambient temperature affecting speed of sound.

- **Optimization & Downsampling**:
  - The raw physics simulation runs at 8000 Hz for 0.5 s (4000 samples).
  - Time-series waveforms (`raw_waveform` and `filtered_waveform`) are downsampled `[::5]` to **800 samples** (`dt = 0.625 ms`) to guarantee high-performance 60 FPS rendering in the browser.
  - Frequency spectrum (`fft_freqs` and `fft_magnitudes`) are sliced `[:160]` covering **0 to 318 Hz**, focusing on infrasonic and low-frequency resonance bands (excitation band 60–120 Hz).

- **Response Schema (`SimulateResponse`)**:
  ```json
  {
    "pipe_info": {
      "pipe_id": "P-101",
      "from_manhole": "MH-001",
      "to_manhole": "MH-002",
      "length_m": 24.5,
      "diameter_mm": 300,
      "slope": 0.012,
      "start_coords": [22.2783, 114.1747],
      "end_coords": [22.2787, 114.1751]
    },
    "ground_truth": {
      "severity_class": 2,
      "severity_label": "Moderate",
      "distance_m": 11.025,
      "snr_db": 15.0,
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
      "raw_waveform": [...800 floats...],
      "filtered_waveform": [...800 floats...],
      "fft_freqs": [...160 floats...],
      "fft_magnitudes": [...160 floats...],
      "classical_tof_m": 11.05
    }
  }
  ```

---

## 2. TypeScript Types (`frontend/src/types/digitalTwin.ts`)

```typescript
export type ClogSeverityId = 0 | 1 | 2 | 3;
export type ClogSeverityLabel = "Clear" | "Minor" | "Moderate" | "Severe";

export interface ManholeNode {
  manhole_id: string;
  lat: number;
  lon: number;
}

export interface SewerPipe {
  pipe_id: string;
  from_manhole: string;
  to_manhole: string;
  length_m: number;
  diameter_mm: number;
  slope: number;
  start_coords: [number, number];
  end_coords: [number, number];
}

export interface NetworkTopologyResponse {
  network_name: string;
  node_count: number;
  pipe_count: number;
  nodes: ManholeNode[];
  pipes: SewerPipe[];
}

export interface SimulateRequest {
  pipe_id: string;
  severity_class: ClogSeverityId;
  distance_ratio: number;
  snr_db: number;
  temp_celsius: number;
}

export interface PredictionResult {
  distance_m: number;
  severity_class: ClogSeverityId;
  severity_label: ClogSeverityLabel;
  probabilities: [number, number, number, number];
  tof_estimate_m: number;
}

export interface SimulateResponse {
  pipe_info: SewerPipe;
  ground_truth: Record<string, number | string>;
  prediction: PredictionResult;
  charts: {
    raw_waveform: number[];      // 800 samples (0-500 ms, dt = 0.625 ms)
    filtered_waveform: number[]; // 800 samples (10-250 Hz bandpass)
    fft_freqs: number[];         // 160 bins (0-318 Hz)
    fft_magnitudes: number[];    // 160 bins
    classical_tof_m: number;
  };
}
```

