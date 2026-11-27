import React, { useMemo } from "react";
import { NetworkTopologyResponse, SewerPipe } from "../types/digitalTwin";
import { Activity, Layers, MapPin, ZoomIn, ZoomOut, RefreshCw } from "lucide-react";

interface NetworkMapProps {
  topology: NetworkTopologyResponse | null;
  activePipeId: string;
  onSelectPipe: (pipe: SewerPipe) => void;
  isLoading?: boolean;
}

export const NetworkMap: React.FC<NetworkMapProps> = ({
  topology,
  activePipeId,
  onSelectPipe,
  isLoading,
}) => {
  const [zoom, setZoom] = React.useState(1);
  const [hoveredPipe, setHoveredPipe] = React.useState<SewerPipe | null>(null);

  // Calculate bounding box and SVG coordinate projection
  const { viewBox, projectCoord } = useMemo(() => {
    if (!topology || !topology.nodes.length) {
      return {
        viewBox: "0 0 800 500",
        projectCoord: (_lat: number, _lon: number) => ({ x: 400, y: 250 }),
      };
    }

    const lats = topology.nodes.map((n) => n.lat);
    const lons = topology.nodes.map((n) => n.lon);

    const minLat = Math.min(...lats);
    const maxLat = Math.max(...lats);
    const minLon = Math.min(...lons);
    const maxLon = Math.max(...lons);

    const padLat = (maxLat - minLat) * 0.1 || 0.0005;
    const padLon = (maxLon - minLon) * 0.1 || 0.0005;

    const width = 800;
    const height = 500;

    const project = (lat: number, lon: number) => {
      const x = ((lon - (minLon - padLon)) / ((maxLon + padLon) - (minLon - padLon))) * width;
      // Invert Y so higher latitude is at top
      const y = height - ((lat - (minLat - padLat)) / ((maxLat + padLat) - (minLat - padLat))) * height;
      return { x, y };
    };

    return {
      viewBox: `0 0 ${width} ${height}`,
      projectCoord: project,
    };
  }, [topology]);

  const activePipe = topology?.pipes.find((p) => p.pipe_id === activePipeId) || hoveredPipe;

  return (
    <div className="bg-[#121A27] border border-[#1E2A3B] rounded-xl p-4 shadow-lg flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between pb-3 border-b border-[#1E2A3B] mb-3">
        <div className="flex items-center space-x-2">
          <Layers className="w-5 h-5 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-200 tracking-wide uppercase">
            HK CSDI Sewerage Network Graph
          </h2>
          <span className="text-xs px-2 py-0.5 rounded-full bg-cyan-950/80 text-cyan-400 border border-cyan-800/50">
            Wan Chai Subnetwork
          </span>
        </div>

        <div className="flex items-center space-x-2">
          <button
            onClick={() => setZoom((z) => Math.min(z + 0.2, 2.5))}
            className="p-1.5 rounded-md bg-[#1E2A3B] hover:bg-slate-700 text-slate-300 transition"
            title="Zoom In"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            onClick={() => setZoom((z) => Math.max(z - 0.2, 0.8))}
            className="p-1.5 rounded-md bg-[#1E2A3B] hover:bg-slate-700 text-slate-300 transition"
            title="Zoom Out"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <button
            onClick={() => setZoom(1)}
            className="p-1.5 rounded-md bg-[#1E2A3B] hover:bg-slate-700 text-slate-300 transition"
            title="Reset View"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* SVG Canvas Map */}
      <div className="relative flex-1 bg-[#0B0F17] rounded-lg border border-[#1E2A3B]/60 overflow-hidden flex items-center justify-center min-h-[340px]">
        {isLoading && (
          <div className="absolute inset-0 bg-[#0B0F17]/80 z-20 flex items-center justify-center space-x-2 text-cyan-400">
            <RefreshCw className="w-5 h-5 animate-spin" />
            <span className="text-sm">Loading GIS topology...</span>
          </div>
        )}

        <svg
          viewBox={viewBox}
          className="w-full h-full cursor-grab active:cursor-grabbing transition-transform duration-200"
          style={{ transform: `scale(${zoom})` }}
        >
          {/* Grid lines */}
          <defs>
            <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
              <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1E2A3B" strokeWidth="0.5" strokeOpacity="0.4" />
            </pattern>
            {/* Glow filter */}
            <filter id="cyanGlow" x="-20%" y="-20%" width="140%" height="140%">
              <feGaussianBlur stdDeviation="3" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          <rect width="100%" height="100%" fill="url(#grid)" />

          {/* Pipes (Edges) */}
          {topology?.pipes.map((pipe) => {
            const start = projectCoord(pipe.start_coords[0], pipe.start_coords[1]);
            const end = projectCoord(pipe.end_coords[0], pipe.end_coords[1]);
            const isActive = pipe.pipe_id === activePipeId;
            const isHovered = hoveredPipe?.pipe_id === pipe.pipe_id;

            // Stroke width scaled by diameter (150-600mm -> 2-5px)
            const strokeW = Math.max(2, (pipe.diameter_mm / 600) * 5);

            return (
              <g key={pipe.pipe_id} className="cursor-pointer">
                {/* Invisible wide hit area */}
                <line
                  x1={start.x}
                  y1={start.y}
                  x2={end.x}
                  y2={end.y}
                  stroke="transparent"
                  strokeWidth="14"
                  onClick={() => onSelectPipe(pipe)}
                  onMouseEnter={() => setHoveredPipe(pipe)}
                  onMouseLeave={() => setHoveredPipe(null)}
                />

                {/* Visible Pipe Line */}
                <line
                  x1={start.x}
                  y1={start.y}
                  x2={end.x}
                  y2={end.y}
                  stroke={
                    isActive
                      ? "#06B6D4"
                      : isHovered
                      ? "#38BDF8"
                      : "#334155"
                  }
                  strokeWidth={isActive ? strokeW + 2 : strokeW}
                  strokeLinecap="round"
                  filter={isActive ? "url(#cyanGlow)" : undefined}
                  className="transition-colors duration-150"
                  onClick={() => onSelectPipe(pipe)}
                  onMouseEnter={() => setHoveredPipe(pipe)}
                  onMouseLeave={() => setHoveredPipe(null)}
                />

                {/* Flow direction indicator for active pipe */}
                {isActive && (
                  <circle
                    cx={(start.x + end.x) / 2}
                    cy={(start.y + end.y) / 2}
                    r="4"
                    fill="#06B6D4"
                    className="animate-ping"
                  />
                )}
              </g>
            );
          })}

          {/* Manhole Nodes */}
          {topology?.nodes.map((node) => {
            const pt = projectCoord(node.lat, node.lon);
            return (
              <g key={node.manhole_id} className="pointer-events-none">
                <circle cx={pt.x} cy={pt.y} r="4.5" fill="#1E293B" stroke="#64748B" strokeWidth="1.5" />
                <circle cx={pt.x} cy={pt.y} r="2" fill="#38BDF8" />
              </g>
            );
          })}
        </svg>

        {/* Legend / Quick Overlay */}
        <div className="absolute top-2 right-2 bg-[#121A27]/90 backdrop-blur-sm border border-[#1E2A3B] rounded-md p-2 text-[11px] text-slate-300 space-y-1">
          <div className="flex items-center space-x-2">
            <span className="w-3 h-1 bg-cyan-400 rounded-sm"></span>
            <span>Active Waveguide</span>
          </div>
          <div className="flex items-center space-x-2">
            <span className="w-3 h-1 bg-slate-600 rounded-sm"></span>
            <span>Sewer Main</span>
          </div>
          <div className="flex items-center space-x-2">
            <span className="w-2 h-2 rounded-full bg-sky-400"></span>
            <span>Manhole Chamber</span>
          </div>
        </div>
      </div>

      {/* GIS Metadata Card */}
      {activePipe && (
        <div className="mt-3 p-3 bg-[#0B0F17] border border-[#1E2A3B] rounded-lg grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
          <div>
            <span className="text-slate-400 block text-[11px]">Pipe Segment</span>
            <span className="font-semibold text-cyan-400 flex items-center space-x-1">
              <MapPin className="w-3 h-3 inline text-cyan-400" />
              <span>{activePipe.pipe_id}</span>
            </span>
          </div>
          <div>
            <span className="text-slate-400 block text-[11px]">Manhole Path</span>
            <span className="font-mono text-slate-200">
              {activePipe.from_manhole} → {activePipe.to_manhole}
            </span>
          </div>
          <div>
            <span className="text-slate-400 block text-[11px]">Length & Diameter</span>
            <span className="font-mono text-slate-200">
              {activePipe.length_m} m | ⌀ {activePipe.diameter_mm} mm
            </span>
          </div>
          <div>
            <span className="text-slate-400 block text-[11px]">Invert Slope</span>
            <span className="font-mono text-slate-200">
              {(activePipe.slope * 100).toFixed(2)}% ({activePipe.slope.toFixed(4)})
            </span>
          </div>
        </div>
      )}
    </div>
  );
};

