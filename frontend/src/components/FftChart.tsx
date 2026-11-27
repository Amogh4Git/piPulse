import React, { useMemo } from "react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceArea,
  Legend,
} from "recharts";
import { BarChart3 } from "lucide-react";

interface FftChartProps {
  fftFreqs: number[];
  fftMagnitudes: number[];
}

export const FftChart: React.FC<FftChartProps> = ({
  fftFreqs,
  fftMagnitudes,
}) => {
  const chartData = useMemo(() => {
    if (!fftFreqs.length) return [];
    return fftFreqs.map((freq, idx) => ({
      freq: Number(freq.toFixed(1)),
      mag: Number((fftMagnitudes[idx] || 0).toFixed(4)),
    }));
  }, [fftFreqs, fftMagnitudes]);

  return (
    <div className="bg-[#121A27] border border-[#1E2A3B] rounded-xl p-4 shadow-lg flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between pb-2 border-b border-[#1E2A3B] mb-2">
        <div className="flex items-center space-x-2">
          <BarChart3 className="w-5 h-5 text-amber-400" />
          <h2 className="text-sm font-semibold text-slate-200 tracking-wide uppercase">
            Infrasonic Spectrum (Frequency Domain)
          </h2>
        </div>
        <div className="flex items-center space-x-2 text-[11px] font-mono">
          <span className="w-2.5 h-2.5 rounded-sm bg-blue-500/20 border border-blue-500/50"></span>
          <span className="text-blue-300">Carrier: 60–120 Hz</span>
        </div>
      </div>

      {/* Chart */}
      <div className="flex-1 w-full min-h-[220px]">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
            <defs>
              <linearGradient id="fftGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#F59E0B" stopOpacity={0.4} />
                <stop offset="95%" stopColor="#F59E0B" stopOpacity={0.0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#1E2A3B" opacity={0.6} />
            <XAxis
              dataKey="freq"
              stroke="#64748B"
              fontSize={10}
              tickFormatter={(v) => `${v}Hz`}
              domain={[0, 320]}
            />
            <YAxis stroke="#64748B" fontSize={10} />
            {/* Highlighted 60–120 Hz Excitation Band */}
            <ReferenceArea
              x1={60}
              x2={120}
              stroke="#38BDF8"
              strokeOpacity={0.3}
              fill="#0284C7"
              fillOpacity={0.12}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0B0F17",
                borderColor: "#1E2A3B",
                borderRadius: "8px",
                fontSize: "11px",
              }}
              labelFormatter={(label) => `Frequency: ${label} Hz`}
              formatter={(value: any) => [Number(value).toFixed(4), "Magnitude"]}
            />
            <Legend
              verticalAlign="top"
              height={28}
              iconType="plainline"
              wrapperStyle={{ fontSize: "11px", color: "#94A3B8" }}
              formatter={() => "Magnitude Spectrum (0–318 Hz)"}
            />
            <Area
              type="monotone"
              dataKey="mag"
              stroke="#F59E0B"
              strokeWidth={1.8}
              fill="url(#fftGradient)"
              isAnimationActive={false}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

