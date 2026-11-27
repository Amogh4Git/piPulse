import React, { useMemo } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from "recharts";
import { Activity } from "lucide-react";

interface WaveformChartProps {
  rawWaveform: number[];
  filteredWaveform: number[];
}

export const WaveformChart: React.FC<WaveformChartProps> = ({
  rawWaveform,
  filteredWaveform,
}) => {
  // Map 800 downsampled points to time in ms (dt = 0.625 ms, total 500 ms)
  const chartData = useMemo(() => {
    if (!rawWaveform.length) return [];
    // Downsample slightly more for silky smooth Recharts rendering (e.g. step of 2 -> 400 pts)
    const step = 2;
    const data = [];
    for (let i = 0; i < rawWaveform.length; i += step) {
      const timeMs = Number((i * 0.625).toFixed(1));
      data.push({
        time: timeMs,
        raw: Number(rawWaveform[i]?.toFixed(4) || 0),
        filtered: Number(filteredWaveform[i]?.toFixed(4) || 0),
      });
    }
    return data;
  }, [rawWaveform, filteredWaveform]);

  return (
    <div className="bg-[#121A27] border border-[#1E2A3B] rounded-xl p-4 shadow-lg flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between pb-2 border-b border-[#1E2A3B] mb-2">
        <div className="flex items-center space-x-2">
          <Activity className="w-5 h-5 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-200 tracking-wide uppercase">
            Acoustic Waveform (Time Domain)
          </h2>
        </div>
        <span className="text-[11px] font-mono text-slate-400">
          Window: 0–500 ms (dt = 0.625 ms, 800 pts)
        </span>
      </div>

      {/* Chart */}
      <div className="flex-1 w-full min-h-[220px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1E2A3B" opacity={0.6} />
            <XAxis
              dataKey="time"
              stroke="#64748B"
              fontSize={10}
              tickFormatter={(v) => `${v}ms`}
              domain={[0, 500]}
            />
            <YAxis stroke="#64748B" fontSize={10} domain={["auto", "auto"]} />
            <Tooltip
              contentStyle={{
                backgroundColor: "#0B0F17",
                borderColor: "#1E2A3B",
                borderRadius: "8px",
                fontSize: "11px",
              }}
              labelFormatter={(label) => `Time: ${label} ms`}
              formatter={(value: any, name: any) => [
                Number(value).toFixed(4),
                name === "raw" ? "Raw (+Rumble)" : "Filtered (10–250 Hz)",
              ]}
            />
            <Legend
              verticalAlign="top"
              height={28}
              iconType="circle"
              wrapperStyle={{ fontSize: "11px", color: "#94A3B8" }}
              formatter={(val) => (val === "raw" ? "Raw (+Rumble)" : "Filtered (10–250 Hz)")}
            />
            <Line
              type="monotone"
              dataKey="raw"
              stroke="#64748B"
              strokeWidth={1}
              dot={false}
              isAnimationActive={false}
              opacity={0.6}
            />
            <Line
              type="monotone"
              dataKey="filtered"
              stroke="#06B6D4"
              strokeWidth={1.8}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
};

