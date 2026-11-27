import { NetworkTopologyResponse, SimulateRequest, SimulateResponse } from "../types/digitalTwin";

const API_BASE_URL = (import.meta as any).env?.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export async function fetchNetworkTopology(maxSegments: number = 250): Promise<NetworkTopologyResponse> {
  const url = `${API_BASE_URL}/api/network?max_segments=${maxSegments}`;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch network topology: ${res.statusText} (${res.status})`);
  }
  return res.json();
}

export async function runSimulation(request: SimulateRequest): Promise<SimulateResponse> {
  const url = `${API_BASE_URL}/api/simulate`;
  const res = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  });
  if (!res.ok) {
    throw new Error(`Failed to run simulation: ${res.statusText} (${res.status})`);
  }
  return res.json();
}
