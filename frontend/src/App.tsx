import React, { useEffect, useState } from "react";
import {
  NetworkTopologyResponse,
  SewerPipe,
  SimulateRequest,
  SimulateResponse,
} from "./types/digitalTwin";
import { fetchNetworkTopology, runSimulation } from "./api/client";
import { NetworkMap } from "./components/NetworkMap";
import { ControlPanel } from "./components/ControlPanel";
import { PipeCrossSection } from "./components/PipeCrossSection";
import { DiagnosticCards } from "./components/DiagnosticCards";
import { WaveformChart } from "./components/WaveformChart";
import { FftChart } from "./components/FftChart";
import { Activity, Radio, Cpu, RefreshCw, AlertCircle } from "lucide-react";

export function App() {
  const [topology, setTopology] = useState<NetworkTopologyResponse | null>(null);
  const [activePipe, setActivePipe] = useState<SewerPipe | null>(null);
  const [simResponse, setSimResponse] = useState<SimulateResponse | null>(null);

  const [isLoadingTopology, setIsLoadingTopology] = useState<boolean>(true);
  const [isSimulating, setIsSimulating] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [simRequest, setSimRequest] = useState<SimulateRequest>({
    pipe_id: "P-001",
    severity_class: 2, // Default: Moderate clog
    distance_ratio: 0.45,
    snr_db: 18.0,
    temp_celsius: 22.0,
  });

  // Fetch network topology on load
  useEffect(() => {
    async function loadTopology() {
      setIsLoadingTopology(true);
      setErrorMessage(null);
      try {
        const data = await fetchNetworkTopology(250);
        setTopology(data);
        if (data.pipes.length > 0) {
          const firstPipe = data.pipes[0];
          setActivePipe(firstPipe);
          setSimRequest((prev) => ({ ...prev, pipe_id: firstPipe.pipe_id }));
          // Automatically run initial simulation
          await executeSimulation(firstPipe.pipe_id, simRequest);
        }
      } catch (err: any) {
        console.error("Failed to load topology:", err);
        setErrorMessage(
          err.message || "Could not connect to FastAPI server at http://127.0.0.1:8000"
        );
      } finally {
        setIsLoadingTopology(false);
      }
    }
    loadTopology();
  }, []);

  // Execution helper
  const executeSimulation = async (pipeId: string, req: SimulateRequest) => {
    setIsSimulating(true);
    setErrorMessage(null);
    try {
      const response = await runSimulation({
        ...req,
        pipe_id: pipeId,
      });
      setSimResponse(response);
    } catch (err: any) {
      console.error("Simulation error:", err);
      setErrorMessage(err.message || "Simulation failed to execute");
    } finally {
      setIsSimulating(false);
    }
  };

  const handleSelectPipe = (pipe: SewerPipe) => {
    setActivePipe(pipe);
    setSimRequest((prev) => ({ ...prev, pipe_id: pipe.pipe_id }));
    executeSimulation(pipe.pipe_id, { ...simRequest, pipe_id: pipe.pipe_id });
  };

  const handleRequestChange = (updates: Partial<SimulateRequest>) => {
    setSimRequest((prev) => ({ ...prev, ...updates }));
  };

  const handleSimulateClick = () => {
    if (activePipe) {
      executeSimulation(activePipe.pipe_id, simRequest);
    }
  };

  return (
    <div className="min-h-screen bg-[#0B0F17] text-slate-100 flex flex-col font-sans">
      {/* Top Navbar */}
      <header className="bg-[#121A27] border-b border-[#1E2A3B] px-6 py-3 flex flex-wrap items-center justify-between gap-4 sticky top-0 z-50">
        <div className="flex items-center space-x-3">
          <div className="p-2 rounded-lg bg-cyan-950/80 border border-cyan-500/50 text-cyan-400">
            <Radio className="w-5 h-5 animate-pulse" />
          </div>
          <div>
            <h1 className="text-base font-bold text-slate-100 tracking-tight flex items-center space-x-2">
              <span>Infrasonic Sewer Clog Detection Digital Twin</span>
              <span className="text-[10px] px-2 py-0.5 rounded bg-cyan-950 border border-cyan-800 text-cyan-300 font-mono">
                CSDI DSD
              </span>
            </h1>
            <p className="text-xs text-slate-400">
              HK Drainage Services Department Waveguide Physics &amp; Multi-Task 1D-CNN Localization
            </p>
          </div>
        </div>

        {/* Status Indicators */}
        <div className="flex items-center space-x-3 text-xs">
          <div className="flex items-center space-x-1.5 px-2.5 py-1 rounded-md bg-[#0B0F17] border border-[#1E2A3B]">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-ping"></span>
            <span className="text-slate-300 font-mono">FastAPI Bridge: Live</span>
          </div>

          <div className="flex items-center space-x-1.5 px-2.5 py-1 rounded-md bg-[#0B0F17] border border-[#1E2A3B]">
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            <span className="text-slate-300 font-mono">Multi-Task 1D-CNN</span>
          </div>

          <div className="flex items-center space-x-1.5 px-2.5 py-1 rounded-md bg-[#0B0F17] border border-[#1E2A3B]">
            <Activity className="w-3.5 h-3.5 text-amber-400" />
            <span className="text-slate-300 font-mono">8000 Hz Infrasonic DSP</span>
          </div>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="flex-1 p-4 lg:p-6 space-y-4 max-w-[1700px] w-full mx-auto">
        {/* Error notification banner */}
        {errorMessage && (
          <div className="p-3 bg-rose-950/70 border border-rose-800/80 rounded-lg flex items-center justify-between text-xs text-rose-200">
            <div className="flex items-center space-x-2">
              <AlertCircle className="w-4 h-4 text-rose-400 flex-shrink-0" />
              <span>{errorMessage}</span>
            </div>
            <button
              onClick={() => handleSimulateClick()}
              className="px-2 py-1 bg-rose-900 hover:bg-rose-800 rounded font-semibold text-[11px] transition"
            >
              Retry
            </button>
          </div>
        )}

        {/* Section 1: KPI Cards */}
        <DiagnosticCards
          prediction={simResponse?.prediction || null}
          groundTruth={simResponse?.ground_truth || null}
          classicalTofM={simResponse?.charts.classical_tof_m}
        />

        {/* Section 2: Map & Control Panel */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* HK CSDI Network Topology Map (7 cols) */}
          <div className="lg:col-span-7 h-[480px]">
            <NetworkMap
              topology={topology}
              activePipeId={simRequest.pipe_id}
              onSelectPipe={handleSelectPipe}
              isLoading={isLoadingTopology}
            />
          </div>

          {/* Controls & Longitudinal Section (5 cols) */}
          <div className="lg:col-span-5 flex flex-col space-y-4 h-[480px]">
            <ControlPanel
              request={simRequest}
              pipeLengthM={activePipe?.length_m || 30.0}
              onChange={handleRequestChange}
              onSimulate={handleSimulateClick}
              isSimulating={isSimulating}
            />

            <div className="flex-1">
              <PipeCrossSection
                pipeInfo={activePipe}
                prediction={simResponse?.prediction || null}
                groundTruth={simResponse?.ground_truth || null}
              />
            </div>
          </div>
        </div>

        {/* Section 3: Dual Charts (Waveform & FFT) */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 h-[300px]">
          <WaveformChart
            rawWaveform={simResponse?.charts.raw_waveform || []}
            filteredWaveform={simResponse?.charts.filtered_waveform || []}
          />
          <FftChart
            fftFreqs={simResponse?.charts.fft_freqs || []}
            fftMagnitudes={simResponse?.charts.fft_magnitudes || []}
          />
        </div>
      </main>

      {/* Footer */}
      <footer className="bg-[#121A27] border-t border-[#1E2A3B] px-6 py-2.5 text-center text-[11px] text-slate-500 font-mono">
        HK CSDI Drainage Services Department Digital Twin System • 1D Acoustic Waveguide Simulation • Zero-phase Butterworth DSP • PyTorch Multi-Task CNN
      </footer>
    </div>
  );
}

export default App;

