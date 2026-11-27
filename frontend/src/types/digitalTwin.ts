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
    raw_waveform: number[]; // 800 samples (0–500 ms, dt = 0.625 ms)
    filtered_waveform: number[]; // 800 samples (10–250 Hz bandpass)
    fft_freqs: number[]; // 160 bins (0–318 Hz)
    fft_magnitudes: number[]; // 160 bins
    classical_tof_m: number;
  };
}

