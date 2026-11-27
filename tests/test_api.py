from fastapi.testclient import TestClient
import pytest

from src.api.server import app

client = TestClient(app)


def test_get_network_topology():
    """Asserts GET /api/network returns non-empty nodes and pipes arrays."""
    response = client.get("/api/network?max_segments=250")
    assert response.status_code == 200

    data = response.json()
    assert "network_name" in data
    assert "node_count" in data
    assert "pipe_count" in data
    assert "nodes" in data
    assert "pipes" in data

    assert len(data["nodes"]) > 0, "Expected non-empty nodes list"
    assert len(data["pipes"]) > 0, "Expected non-empty pipes list"

    sample_node = data["nodes"][0]
    assert "manhole_id" in sample_node
    assert "lat" in sample_node
    assert "lon" in sample_node

    sample_pipe = data["pipes"][0]
    assert "pipe_id" in sample_pipe
    assert "from_manhole" in sample_pipe
    assert "to_manhole" in sample_pipe
    assert "length_m" in sample_pipe
    assert "diameter_mm" in sample_pipe
    assert "slope" in sample_pipe
    assert len(sample_pipe["start_coords"]) == 2
    assert len(sample_pipe["end_coords"]) == 2


def test_post_simulate():
    """Asserts POST /api/simulate returns 200 OK with 800-element waveform lists and 160-element FFT lists."""
    # First get a valid pipe_id from network
    net_resp = client.get("/api/network?max_segments=10")
    assert net_resp.status_code == 200
    first_pipe_id = net_resp.json()["pipes"][0]["pipe_id"]

    payload = {
        "pipe_id": first_pipe_id,
        "severity_class": 2,
        "distance_ratio": 0.45,
        "snr_db": 18.0,
        "temp_celsius": 21.0,
    }

    response = client.post("/api/simulate", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "pipe_info" in data
    assert "ground_truth" in data
    assert "prediction" in data
    assert "charts" in data

    charts = data["charts"]
    assert "raw_waveform" in charts
    assert "filtered_waveform" in charts
    assert "fft_freqs" in charts
    assert "fft_magnitudes" in charts
    assert "classical_tof_m" in charts

    # Assert exact downsampled array sizes for 60fps charting
    assert len(charts["raw_waveform"]) == 800, (
        f"Expected 800 samples in raw_waveform, got {len(charts['raw_waveform'])}"
    )
    assert len(charts["filtered_waveform"]) == 800, (
        f"Expected 800 samples in filtered_waveform, got {len(charts['filtered_waveform'])}"
    )
    assert len(charts["fft_freqs"]) == 160, (
        f"Expected 160 bins in fft_freqs, got {len(charts['fft_freqs'])}"
    )
    assert len(charts["fft_magnitudes"]) == 160, (
        f"Expected 160 bins in fft_magnitudes, got {len(charts['fft_magnitudes'])}"
    )

    pred = data["prediction"]
    assert "distance_m" in pred
    assert "severity_class" in pred
    assert "severity_label" in pred
    assert len(pred["probabilities"]) == 4
    assert abs(sum(pred["probabilities"]) - 1.0) < 1e-4

