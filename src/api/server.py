from pathlib import Path
from typing import Any, Dict, List, Union
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.contracts import CLOG_CLASSES
from src.logger import get_logger
from src.models.inference import MockSewerPredictor, PyTorchSewerPredictor
from src.simulation.data_provider import SimulationDataProvider

logger = get_logger("api_server")

app = FastAPI(
    title="Infrasonic Sewer Clog Detection Digital Twin API",
    description="REST API serving HK CSDI network graph and 1D waveguide acoustic simulation & inference.",
    version="1.0.0",
)

# Configure CORSMiddleware allowing all origins (*)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instantiate data provider
data_provider = SimulationDataProvider()

# Load PyTorchSewerPredictor if weights/best_model.pt exists, else MockSewerPredictor
weights_path = Path("weights/best_model.pt")
if weights_path.is_file():
    logger.info(f"Loading PyTorchSewerPredictor from {weights_path}")
    predictor = PyTorchSewerPredictor(str(weights_path))
else:
    logger.info("Weights not found; falling back to MockSewerPredictor")
    predictor = MockSewerPredictor()


# --- Pydantic Schemas matching Section 5.2 TypeScript interfaces ---


class ManholeNode(BaseModel):
    manhole_id: str
    lat: float
    lon: float


class SewerPipe(BaseModel):
    pipe_id: str
    from_manhole: str
    to_manhole: str
    length_m: float
    diameter_mm: int
    slope: float
    start_coords: List[float]
    end_coords: List[float]


class NetworkTopologyResponse(BaseModel):
    network_name: str
    node_count: int
    pipe_count: int
    nodes: List[ManholeNode]
    pipes: List[SewerPipe]


class SimulateRequest(BaseModel):
    pipe_id: str = Field(..., description="Target sewage pipe identifier")
    severity_class: int = Field(0, ge=0, le=3, description="0=Clear, 1=Minor, 2=Moderate, 3=Severe")
    distance_ratio: float = Field(0.5, ge=0.05, le=0.95, description="Relative position along pipe length")
    snr_db: float = Field(20.0, ge=0.0, le=40.0, description="Signal-to-noise ratio in dB")
    temp_celsius: float = Field(20.0, ge=5.0, le=45.0, description="Ambient sewage temperature in °C")


class PredictionResultModel(BaseModel):
    distance_m: float
    severity_class: int
    severity_label: str
    probabilities: List[float]
    tof_estimate_m: float


class ChartsModel(BaseModel):
    raw_waveform: List[float]
    filtered_waveform: List[float]
    fft_freqs: List[float]
    fft_magnitudes: List[float]
    classical_tof_m: float


class SimulateResponse(BaseModel):
    pipe_info: SewerPipe
    ground_truth: Dict[str, Union[float, int, str]]
    prediction: PredictionResultModel
    charts: ChartsModel


# --- Endpoints ---


@app.get("/api/network", response_model=NetworkTopologyResponse)
def get_network(max_segments: int = Query(250, ge=1, le=1000)):
    """Returns the HK CSDI manhole-pipe topology network graph."""
    graph = data_provider.get_network_graph(max_segments=max_segments)
    return graph


@app.post("/api/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest):
    """Simulates 1D acoustic waveguide propagation, performs DSP spectral & ToF extraction,

    and runs multi-task AI inference.
    """
    sim_data = data_provider.simulate_pipe_for_dashboard(
        pipe_id=req.pipe_id,
        severity_class=req.severity_class,
        distance_ratio=req.distance_ratio,
        snr_db=req.snr_db,
        temp_celsius=req.temp_celsius,
    )

    pipe_info = sim_data["pipe_info"]
    ground_truth = sim_data["ground_truth"]
    ui_signals = sim_data["ui_signals"]
    cnn_input = sim_data["cnn_input_tensor"]

    # AI Multi-task inference
    pred_res = predictor.predict(
        processed_signal=cnn_input,
        tof_estimate_m=ui_signals["classical_tof_m"],
    )

    return SimulateResponse(
        pipe_info=SewerPipe(**pipe_info),
        ground_truth=ground_truth,
        prediction=PredictionResultModel(**pred_res),
        charts=ChartsModel(**ui_signals),
    )


@app.get("/api/health")
def health():
    return {"status": "ok", "predictor": predictor.__class__.__name__}

