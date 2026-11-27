import React from "react";
import { ClogSeverityId, SimulateRequest } from "../types/digitalTwin";
import { Sliders, ShieldCheck, AlertTriangle, AlertOctagon, Flame, Waves, Thermometer, Volume2, Play } from "lucide-react";

interface ControlPanelProps {
  request: SimulateRequest;
  pipeLengthM: number;
  onChange: (updates: Partial<SimulateRequest>) => void;
  onSimulate: () => void;
  isSimulating?: boolean;
}

const SEVERITY_BUTTONS: {
  id: ClogSeverityId;
  label: string;
  desc: string;
  color: string;
  icon: React.ReactNode;
}[] = [
  {
    id: 0,
    label: "Clear",
    desc: "0-5% Area",
    color: "border-emerald-500 bg-emerald-950/40 text-emerald-400 hover:bg-emerald-900/50",
    icon: <ShieldCheck className="w-4 h-4" />,
  },
  {
    id: 1,
    label: "Minor",
    desc: "10-30% Area",
    color: "border-sky-500 bg-sky-950/40 text-sky-400 hover:bg-sky-900/50",
    icon: <Waves className="w-4 h-4" />,
  },
  {
    id: 2,
    label: "Moderate",
    desc: "31-70% Area",
    color: "border-amber-500 bg-amber-950/40 text-amber-400 hover:bg-amber-900/50",
    icon: <AlertTriangle className="w-4 h-4" />,
  },
  {
    id: 3,
    label: "Severe",
    desc: "71-98% Area",
    color: "border-rose-500 bg-rose-950/40 text-rose-400 hover:bg-rose-900/50",
    icon: <AlertOctagon className="w-4 h-4" />,
  },
];

export const ControlPanel: React.FC<ControlPanelProps> = ({
  request,
  pipeLengthM,
  onChange,
  onSimulate,
  isSimulating,
}) => {
  const isClear = request.severity_class === 0;
  const currentDistanceM = (request.distance_ratio * pipeLengthM).toFixed(1);

  return (
    <div className="bg-[#121A27] border border-[#1E2A3B] rounded-xl p-4 shadow-lg flex flex-col space-y-4">
      {/* Title */}
      <div className="flex items-center justify-between pb-3 border-b border-[#1E2A3B]">
        <div className="flex items-center space-x-2">
          <Sliders className="w-5 h-5 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-200 tracking-wide uppercase">
            Simulation Parameters
          </h2>
        </div>
        <span className="text-xs text-slate-400 font-mono">
          Target: {request.pipe_id}
        </span>
      </div>

      {/* Clog Severity Select */}
      <div>
        <label className="text-xs font-medium text-slate-300 mb-2 block">
          Clog Severity Category
        </label>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {SEVERITY_BUTTONS.map((btn) => {
            const isSelected = request.severity_class === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                onClick={() => onChange({ severity_class: btn.id })}
                className={`flex flex-col items-center justify-center p-2.5 rounded-lg border transition ${
                  isSelected
                    ? `${btn.color} ring-2 ring-cyan-400 ring-offset-1 ring-offset-[#0B0F17]`
                    : "border-[#1E2A3B] bg-[#0B0F17] text-slate-400 hover:border-slate-600 hover:text-slate-200"
                }`}
              >
                <div className="flex items-center space-x-1.5">
                  {btn.icon}
                  <span className="font-semibold text-xs">{btn.label}</span>
                </div>
                <span className="text-[10px] text-slate-400 mt-0.5">{btn.desc}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Blockage Position Slider (Locked when Clear) */}
      <div className={`transition-opacity ${isClear ? "opacity-40" : "opacity-100"}`}>
        <div className="flex items-center justify-between mb-1.5">
          <label className="text-xs font-medium text-slate-300">
            Blockage Position along Pipe
          </label>
          <div className="text-xs font-mono text-cyan-400">
            {isClear ? "N/A (Clear Pipe)" : `${(request.distance_ratio * 100).toFixed(0)}% (~${currentDistanceM} m)`}
          </div>
        </div>
        <input
          type="range"
          min="0.05"
          max="0.95"
          step="0.01"
          disabled={isClear}
          value={request.distance_ratio}
          onChange={(e) => onChange({ distance_ratio: parseFloat(e.target.value) })}
          className="w-full h-1.5 bg-[#0B0F17] rounded-lg appearance-none cursor-pointer accent-cyan-400 disabled:cursor-not-allowed"
        />
        <div className="flex justify-between text-[10px] text-slate-400 mt-1">
          <span>0.05 L (Near Inlet)</span>
          <span>0.50 L (Midpoint)</span>
          <span>0.95 L (Near Outlet)</span>
        </div>
      </div>

      {/* SNR and Temperature Sliders */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Acoustic SNR */}
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <label className="text-xs font-medium text-slate-300 flex items-center space-x-1">
              <Volume2 className="w-3.5 h-3.5 text-cyan-400" />
              <span>Acoustic SNR</span>
            </label>
            <span className="text-xs font-mono text-cyan-400">
              {request.snr_db.toFixed(1)} dB
            </span>
          </div>
          <input
            type="range"
            min="0"
            max="30"
            step="0.5"
            value={request.snr_db}
            onChange={(e) => onChange({ snr_db: parseFloat(e.target.value) })}
            className="w-full h-1.5 bg-[#0B0F17] rounded-lg appearance-none cursor-pointer accent-cyan-400"
          />
          <div className="flex justify-between text-[10px] text-slate-400 mt-1">
            <span>0 dB (High Noise)</span>
            <span>30 dB (Quiet)</span>
          </div>
        </div>

        {/* Sewer Temperature */}
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <label className="text-xs font-medium text-slate-300 flex items-center space-x-1">
              <Thermometer className="w-3.5 h-3.5 text-cyan-400" />
              <span>Sewer Temperature</span>
            </label>
            <span className="text-xs font-mono text-cyan-400">
              {request.temp_celsius.toFixed(1)} °C
            </span>
          </div>
          <input
            type="range"
            min="10"
            max="32"
            step="0.5"
            value={request.temp_celsius}
            onChange={(e) => onChange({ temp_celsius: parseFloat(e.target.value) })}
            className="w-full h-1.5 bg-[#0B0F17] rounded-lg appearance-none cursor-pointer accent-cyan-400"
          />
          <div className="flex justify-between text-[10px] text-slate-400 mt-1">
            <span>10 °C (Winter)</span>
            <span>32 °C (HK Summer)</span>
          </div>
        </div>
      </div>

      {/* Run Simulation CTA */}
      <button
        type="button"
        onClick={onSimulate}
        disabled={isSimulating}
        className="w-full py-2.5 px-4 bg-gradient-to-r from-cyan-600 to-cyan-500 hover:from-cyan-500 hover:to-cyan-400 text-slate-950 font-bold text-sm rounded-lg transition shadow-md shadow-cyan-900/30 flex items-center justify-center space-x-2 disabled:opacity-50"
      >
        <Play className="w-4 h-4 fill-current" />
        <span>{isSimulating ? "Synthesizing Waveguide..." : "Run Acoustic Simulation & AI Inference"}</span>
      </button>
    </div>
  );
};

