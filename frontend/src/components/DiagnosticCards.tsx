import React from "react";
import { PredictionResult } from "../types/digitalTwin";
import { Activity, CheckCircle2, AlertTriangle, AlertOctagon, Gauge, Ruler, Cpu } from "lucide-react";

interface DiagnosticCardsProps {
  prediction: PredictionResult | null;
  groundTruth: Record<string, number | string> | null;
  classicalTofM?: number;
}

const CLASS_CONFIG = [
  { label: "Clear", color: "bg-emerald-500", text: "text-emerald-400", border: "border-emerald-500/40" },
  { label: "Minor", color: "bg-sky-500", text: "text-sky-400", border: "border-sky-500/40" },
  { label: "Moderate", color: "bg-amber-500", text: "text-amber-400", border: "border-amber-500/40" },
  { label: "Severe", color: "bg-rose-500", text: "text-rose-400", border: "border-rose-500/40" },
];

export const DiagnosticCards: React.FC<DiagnosticCardsProps> = ({
  prediction,
  groundTruth,
  classicalTofM = 0,
}) => {
  const predClass = prediction?.severity_class ?? 0;
  const predLabel = prediction?.severity_label || "Clear";
  const probs = prediction?.probabilities || [0.95, 0.03, 0.01, 0.01];

  const cnnDist = prediction?.distance_m ?? 0;
  const tofDist = classicalTofM;
  const gtDist = typeof groundTruth?.distance_m === "number" ? groundTruth.distance_m : 0;

  const cnnDelta = Math.abs(cnnDist - gtDist);
  const tofDelta = Math.abs(tofDist - gtDist);

  const activeConfig = CLASS_CONFIG[predClass] || CLASS_CONFIG[0];
  const maxProbPct = (Math.max(...probs) * 100).toFixed(1);

  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
      {/* Card 1: Severity Assessment */}
      <div className="bg-[#121A27] border border-[#1E2A3B] rounded-xl p-4 shadow-lg flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
              Diagnostic Assessment
            </span>
            <span className="text-[11px] font-mono text-cyan-400">1D-CNN Head</span>
          </div>

          <div className="flex items-center space-x-3 my-2">
            <div className={`p-2.5 rounded-lg border ${activeConfig.border} bg-[#0B0F17]`}>
              {predClass === 0 ? (
                <CheckCircle2 className="w-6 h-6 text-emerald-400" />
              ) : predClass === 1 ? (
                <Activity className="w-6 h-6 text-sky-400" />
              ) : predClass === 2 ? (
                <AlertTriangle className="w-6 h-6 text-amber-400" />
              ) : (
                <AlertOctagon className="w-6 h-6 text-rose-400" />
              )}
            </div>

            <div>
              <div className="flex items-center space-x-2">
                <span className={`text-xl font-bold ${activeConfig.text}`}>
                  {predLabel}
                </span>
                <span className="text-xs px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 font-mono">
                  {maxProbPct}%
                </span>
              </div>
              <span className="text-xs text-slate-400">
                {predClass === 0
                  ? "Pipe bore clear (free acoustic propagation)"
                  : predClass === 1
                  ? "Minor sediment / silt deposition"
                  : predClass === 2
                  ? "Moderate grease / fatberg formation"
                  : "Critical blockage requiring urgent jetting"}
              </span>
            </div>
          </div>
        </div>

        <div className="pt-2 border-t border-[#1E2A3B] flex items-center justify-between text-[11px] text-slate-400">
          <span>Target Accuracy</span>
          <span className="font-mono text-emerald-400 font-semibold">Macro F1 &gt; 92%</span>
        </div>
      </div>

      {/* Card 2: Distance Localization Comparison */}
      <div className="bg-[#121A27] border border-[#1E2A3B] rounded-xl p-4 shadow-lg flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider flex items-center space-x-1.5">
              <Ruler className="w-3.5 h-3.5 text-cyan-400" />
              <span>Blockage Localization</span>
            </span>
            <span className="text-[11px] font-mono text-cyan-400">Target &lt; 0.8m MAE</span>
          </div>

          <div className="space-y-2 mt-2">
            {/* 1D-CNN Distance */}
            <div className="flex items-center justify-between p-1.5 rounded bg-[#0B0F17] border border-[#1E2A3B]">
              <span className="text-xs text-slate-300 flex items-center space-x-1.5">
                <Cpu className="w-3.5 h-3.5 text-cyan-400" />
                <span>1D-CNN AI Head</span>
              </span>
              <div className="text-right">
                <span className="text-xs font-mono font-bold text-cyan-300">
                  {cnnDist.toFixed(2)} m
                </span>
                <span className="text-[10px] text-slate-500 font-mono ml-2">
                  (Δ {cnnDelta.toFixed(2)}m)
                </span>
              </div>
            </div>

            {/* Classical ToF Distance */}
            <div className="flex items-center justify-between p-1.5 rounded bg-[#0B0F17] border border-[#1E2A3B]">
              <span className="text-xs text-slate-300 flex items-center space-x-1.5">
                <Gauge className="w-3.5 h-3.5 text-amber-400" />
                <span>Classical ToF Correlator</span>
              </span>
              <div className="text-right">
                <span className="text-xs font-mono font-bold text-amber-300">
                  {tofDist.toFixed(2)} m
                </span>
                <span className="text-[10px] text-slate-500 font-mono ml-2">
                  (Δ {tofDelta.toFixed(2)}m)
                </span>
              </div>
            </div>

            {/* Ground Truth */}
            <div className="flex items-center justify-between p-1.5 rounded bg-[#0B0F17] border border-cyan-800/40">
              <span className="text-xs text-slate-400">Ground Truth Position</span>
              <span className="text-xs font-mono font-bold text-slate-200">
                {gtDist.toFixed(2)} m
              </span>
            </div>
          </div>
        </div>

        <div className="pt-2 border-t border-[#1E2A3B] flex items-center justify-between text-[11px] text-slate-400">
          <span>AI Regression Status</span>
          <span className={`font-mono font-semibold ${cnnDelta < 0.8 ? "text-emerald-400" : "text-amber-400"}`}>
            {cnnDelta < 0.8 ? "✓ Within Tolerance" : "Evaluating Tolerance"}
          </span>
        </div>
      </div>

      {/* Card 3: 4-Bar Softmax Confidence Breakdown */}
      <div className="bg-[#121A27] border border-[#1E2A3B] rounded-xl p-4 shadow-lg flex flex-col justify-between">
        <div>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
              Softmax Probability Distribution
            </span>
            <span className="text-[11px] font-mono text-cyan-400">4-Class Head</span>
          </div>

          <div className="space-y-2 mt-2">
            {CLASS_CONFIG.map((cfg, idx) => {
              const prob = probs[idx] || 0;
              const pct = (prob * 100).toFixed(1);
              return (
                <div key={cfg.label} className="space-y-0.5">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-slate-300 font-medium">{cfg.label}</span>
                    <span className="font-mono text-slate-400">{pct}%</span>
                  </div>
                  <div className="w-full h-1.5 bg-[#0B0F17] rounded-full overflow-hidden">
                    <div
                      className={`h-full ${cfg.color} transition-all duration-300`}
                      style={{ width: `${pct}%` }}
                    ></div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="pt-2 border-t border-[#1E2A3B] flex items-center justify-between text-[11px] text-slate-400">
          <span>Probability Sum</span>
          <span className="font-mono text-slate-300">
            {(probs.reduce((a, b) => a + b, 0)).toFixed(4)} (Normalized)
          </span>
        </div>
      </div>
    </div>
  );
};

