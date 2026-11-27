import React from "react";
import { PredictionResult, SewerPipe } from "../types/digitalTwin";
import { Radio, Eye, Crosshair } from "lucide-react";

interface PipeCrossSectionProps {
  pipeInfo: SewerPipe | null;
  prediction: PredictionResult | null;
  groundTruth: Record<string, number | string> | null;
}

export const PipeCrossSection: React.FC<PipeCrossSectionProps> = ({
  pipeInfo,
  prediction,
  groundTruth,
}) => {
  const pipeLen = pipeInfo?.length_m || 30.0;
  const gtDist = typeof groundTruth?.distance_m === "number" ? groundTruth.distance_m : 0;
  const predDist = prediction?.distance_m || 0;
  const severityClass = prediction?.severity_class ?? 0;
  const isClear = severityClass === 0;

  // Percentage along the horizontal pipe length
  const gtPct = Math.min(Math.max((gtDist / pipeLen) * 100, 2), 98);
  const predPct = Math.min(Math.max((predDist / pipeLen) * 100, 2), 98);

  const severityColors = {
    0: { border: "border-emerald-500", bg: "bg-emerald-500", text: "text-emerald-400" },
    1: { border: "border-sky-500", bg: "bg-sky-500", text: "text-sky-400" },
    2: { border: "border-amber-500", bg: "bg-amber-500", text: "text-amber-400" },
    3: { border: "border-rose-500", bg: "bg-rose-500", text: "text-rose-400" },
  }[severityClass] || { border: "border-cyan-500", bg: "bg-cyan-500", text: "text-cyan-400" };

  return (
    <div className="bg-[#121A27] border border-[#1E2A3B] rounded-xl p-4 shadow-lg flex flex-col space-y-3">
      {/* Header */}
      <div className="flex items-center justify-between pb-2 border-b border-[#1E2A3B]">
        <div className="flex items-center space-x-2">
          <Eye className="w-5 h-5 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-200 tracking-wide uppercase">
            Acoustic Waveguide Pipe Longitudinal Section
          </h2>
        </div>
        <div className="flex items-center space-x-3 text-xs">
          <div className="flex items-center space-x-1.5">
            <span className="w-2.5 h-2.5 rounded-full border border-dashed border-cyan-400 bg-cyan-950"></span>
            <span className="text-slate-400">Ground Truth ({gtDist.toFixed(1)} m)</span>
          </div>
          <div className="flex items-center space-x-1.5">
            <span className={`w-2.5 h-2.5 rounded-full ${severityColors.bg}`}></span>
            <span className="text-slate-400">1D-CNN ({predDist.toFixed(1)} m)</span>
          </div>
        </div>
      </div>

      {/* Schematic Container */}
      <div className="relative pt-6 pb-8 px-8 bg-[#0B0F17] border border-[#1E2A3B]/60 rounded-lg overflow-hidden">
        {/* Distance markers along pipe */}
        <div className="absolute top-1 left-8 right-8 flex justify-between text-[10px] text-slate-500 font-mono">
          <span>0 m (Inlet MH)</span>
          <span>{(pipeLen * 0.25).toFixed(1)} m</span>
          <span>{(pipeLen * 0.5).toFixed(1)} m (Mid)</span>
          <span>{(pipeLen * 0.75).toFixed(1)} m</span>
          <span>{pipeLen.toFixed(1)} m (Outlet MH)</span>
        </div>

        {/* Emitter Chamber (Left) */}
        <div className="absolute left-1 top-1/2 -translate-y-1/2 flex flex-col items-center">
          <div className="w-6 h-14 bg-cyan-950/80 border border-cyan-500 rounded-l-md flex items-center justify-center text-cyan-400 shadow-sm shadow-cyan-500/20">
            <Radio className="w-4 h-4 animate-pulse" />
          </div>
          <span className="text-[9px] text-cyan-400 font-mono mt-1">Transducer</span>
        </div>

        {/* Manhole Chamber (Right) */}
        <div className="absolute right-1 top-1/2 -translate-y-1/2 flex flex-col items-center">
          <div className="w-6 h-14 bg-slate-900 border border-slate-600 rounded-r-md flex items-center justify-center text-slate-400">
            <div className="w-2 h-8 border-l border-r border-slate-600"></div>
          </div>
          <span className="text-[9px] text-slate-400 font-mono mt-1">Far Manhole</span>
        </div>

        {/* Pipe Body */}
        <div className="relative h-16 w-full bg-slate-900/90 border-t-4 border-b-4 border-slate-700 rounded-sm overflow-hidden flex flex-col justify-end">
          {/* Internal wastewater flow level */}
          <div className="w-full h-4 bg-gradient-to-r from-blue-950/80 via-cyan-950/60 to-blue-950/80 border-t border-cyan-800/40 relative">
            <div className="absolute inset-0 bg-cyan-400/5 animate-pulse"></div>
          </div>

          {/* Sound wave propagation pulse */}
          <div className="absolute inset-0 pointer-events-none opacity-20 bg-[radial-gradient(ellipse_at_left,_var(--tw-gradient-stops))] from-cyan-400 via-transparent to-transparent"></div>

          {/* Ground Truth Blockage Marker */}
          {!isClear && gtDist > 0 && (
            <div
              className="absolute top-0 bottom-0 w-1 border-r-2 border-dashed border-cyan-400 pointer-events-none z-10"
              style={{ left: `${gtPct}%` }}
            >
              <div className="absolute -top-5 -left-3 px-1 rounded bg-cyan-950 border border-cyan-400 text-[9px] text-cyan-300 font-mono">
                GT
              </div>
            </div>
          )}

          {/* Predicted Blockage Object */}
          {!isClear && predDist > 0 ? (
            <div
              className={`absolute top-0 bottom-4 w-4 -translate-x-1/2 rounded-b-md ${severityColors.bg} bg-opacity-80 border-x ${severityColors.border} shadow-lg transition-all duration-300 flex items-center justify-center z-20`}
              style={{ left: `${predPct}%` }}
            >
              <Crosshair className="w-3 h-3 text-slate-950 stroke-[2.5]" />
              <div
                className={`absolute -bottom-6 -left-6 px-1.5 py-0.5 rounded ${severityColors.border} bg-[#0B0F17] text-[10px] ${severityColors.text} font-bold font-mono whitespace-nowrap shadow-md`}
              >
                AI {predDist.toFixed(1)} m
              </div>
            </div>
          ) : (
            <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
              <span className="text-xs font-semibold text-emerald-400/70 tracking-wider uppercase font-mono">
                Clear Bore — Unobstructed Acoustic Waveguide
              </span>
            </div>
          )}
        </div>

        {/* Tick markers */}
        <div className="absolute bottom-1.5 left-8 right-8 flex justify-between">
          {[0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100].map((t) => (
            <div key={t} className="w-px h-1.5 bg-slate-700"></div>
          ))}
        </div>
      </div>
    </div>
  );
};

