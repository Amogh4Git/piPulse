import json
from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd

from src.contracts import MAX_PIPE_LENGTH_M
from src.logger import get_logger

logger = get_logger("csdi_loader")


def compute_pipe_attenuation(diameter_mm: float, freq_hz: float = 80.0) -> float:
    """Kirchhoff visco-thermal boundary layer damping:

    alpha = clip(0.00025 * sqrt(freq_hz) / max(diameter_mm / 2000.0, 0.05), 0.005, 0.06).
    Narrower pipes attenuate waves faster.
    """
    radius_m = max(float(diameter_mm) / 2000.0, 0.05)
    raw_alpha = (0.00025 * np.sqrt(freq_hz)) / radius_m
    alpha = float(np.clip(raw_alpha, 0.005, 0.06))
    return alpha


def _generate_empirical_hk_network(n_nodes: int = 45, seed: int = 42) -> pd.DataFrame:
    """Generates synthetic empirical HK sewer network around Wan Chai

    (lat ~ 22.2783, lon ~ 114.1747) with standard HK diameters [150, 225, 300, 375, 450, 600] mm.
    """
    rng = np.random.default_rng(seed)
    base_lat = 22.2783
    base_lon = 114.1747

    # Wan Chai grid/scatter nodes
    node_ids = [f"MH-{i+1:03d}" for i in range(n_nodes)]
    # Lat/Lon spans roughly 500m x 500m (1 deg lat ~ 111 km, 1 deg lon ~ 102 km)
    lats = base_lat + rng.uniform(-0.0025, 0.0025, size=n_nodes)
    lons = base_lon + rng.uniform(-0.0025, 0.0025, size=n_nodes)

    node_dict = {
        nid: (float(lats[i]), float(lons[i]))
        for i, nid in enumerate(node_ids)
    }

    hk_diameters = [150, 225, 300, 375, 450, 600]
    pipes = []
    pipe_idx = 1

    # Connect nodes using k-nearest neighbors to ensure a realistic connected network
    coords = np.column_stack([lats, lons])
    # Approximate distance in meters
    lat_scale = 111000.0
    lon_scale = 102000.0

    connected_pairs = set()

    for i in range(n_nodes):
        # Find 2-3 closest neighbors
        dists = []
        for j in range(n_nodes):
            if i == j:
                continue
            dy = (coords[j, 0] - coords[i, 0]) * lat_scale
            dx = (coords[j, 1] - coords[i, 1]) * lon_scale
            dist_m = float(np.sqrt(dx * dx + dy * dy))
            dists.append((dist_m, j))
        dists.sort(key=lambda x: x[0])

        # Pick 2-3 nearest neighbors with valid length
        num_connections = rng.integers(2, 4)
        for dist_m, j in dists[:num_connections]:
            pair = tuple(sorted([i, j]))
            if pair in connected_pairs:
                continue
            # Ensure length is in [3.0, 50.0]
            clamped_length = float(np.clip(dist_m, 6.0, 48.0))
            connected_pairs.add(pair)

            u_id, v_id = node_ids[pair[0]], node_ids[pair[1]]
            diam = int(rng.choice(hk_diameters))
            slope = float(np.round(rng.uniform(0.005, 0.035), 4))

            pipes.append({
                "pipe_id": f"P-{pipe_idx:03d}",
                "from_manhole": u_id,
                "to_manhole": v_id,
                "length_m": round(clamped_length, 2),
                "diameter_mm": diam,
                "slope": slope,
                "start_coords": list(node_dict[u_id]),
                "end_coords": list(node_dict[v_id]),
            })
            pipe_idx += 1

    return pd.DataFrame(pipes)


def load_csdi_pipe_catalog(
    filepath: Optional[str] = None,
    min_length_m: float = 3.0,
    max_length_m: float = MAX_PIPE_LENGTH_M,
) -> pd.DataFrame:
    """Parses Hong Kong CSDI DSD Pipe (Sewage) CSV or synthesizes empirical HK network if missing.

    CSDI Columns:
      FEAT_NUM -> pipe_id
      FR_PNT -> from_manhole
      TO_PNT -> to_manhole
      WIDTH -> diameter_mm
      GEOMETRY__Length -> length_m
      slope = (US_IL - DS_IL) / length_m
    """
    if filepath and Path(filepath).is_file():
        logger.info(f"Loading HK CSDI sewage pipe catalog from: {filepath}")
        df_raw = pd.read_csv(filepath)

        rename_map = {
            "FEAT_NUM": "pipe_id",
            "FR_PNT": "from_manhole",
            "TO_PNT": "to_manhole",
            "WIDTH": "diameter_mm",
            "GEOMETRY__Length": "length_m",
        }
        df = df_raw.rename(columns=rename_map)

        if "US_IL" in df.columns and "DS_IL" in df.columns and "length_m" in df.columns:
            df["slope"] = (df["US_IL"] - df["DS_IL"]) / df["length_m"].replace(0, np.nan)
            df["slope"] = df["slope"].fillna(0.01).abs()
        elif "slope" not in df.columns:
            df["slope"] = 0.015

        # Filter valid lengths and diameters
        df = df[
            (df["length_m"] >= min_length_m)
            & (df["length_m"] <= max_length_m)
            & (df["diameter_mm"] >= 100)
            & (df["diameter_mm"] <= 1500)
        ].copy()

        if "start_coords" not in df.columns or "end_coords" not in df.columns:
            # Generate placeholder Wan Chai coordinates if geometry coordinates not in CSV
            rng = np.random.default_rng(42)
            df["start_coords"] = [[22.2783 + rng.uniform(-0.002, 0.002), 114.1747 + rng.uniform(-0.002, 0.002)] for _ in range(len(df))]
            df["end_coords"] = [[22.2783 + rng.uniform(-0.002, 0.002), 114.1747 + rng.uniform(-0.002, 0.002)] for _ in range(len(df))]

        return df

    logger.info("CSDI file not found; generating empirical HK Wan Chai network.")
    return _generate_empirical_hk_network(n_nodes=45, seed=42)


def export_network_topology_for_ui(
    pipe_df: pd.DataFrame,
    output_path: str = "data/network_topology.json",
    max_segments: int = 250,
) -> dict:
    """Exports network topology to data/network_topology.json matching NetworkTopologyResponse schema."""
    sub_df = pipe_df.head(max_segments)

    # Collect unique nodes
    nodes_map = {}
    pipes_list = []

    for _, row in sub_df.iterrows():
        u = str(row["from_manhole"])
        v = str(row["to_manhole"])
        sc = list(row["start_coords"])
        ec = list(row["end_coords"])

        if u not in nodes_map:
            nodes_map[u] = {"manhole_id": u, "lat": float(sc[0]), "lon": float(sc[1])}
        if v not in nodes_map:
            nodes_map[v] = {"manhole_id": v, "lat": float(ec[0]), "lon": float(ec[1])}

        pipes_list.append({
            "pipe_id": str(row["pipe_id"]),
            "from_manhole": u,
            "to_manhole": v,
            "length_m": float(row["length_m"]),
            "diameter_mm": int(row["diameter_mm"]),
            "slope": float(row["slope"]),
            "start_coords": [float(sc[0]), float(sc[1])],
            "end_coords": [float(ec[0]), float(ec[1])],
        })

    payload = {
        "network_name": "HK_CSDI_Wan_Chai_Sewage_Subnetwork",
        "node_count": len(nodes_map),
        "pipe_count": len(pipes_list),
        "nodes": list(nodes_map.values()),
        "pipes": pipes_list,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    logger.info(f"Exported topology with {len(nodes_map)} nodes and {len(pipes_list)} pipes to {output_path}")
    return payload

