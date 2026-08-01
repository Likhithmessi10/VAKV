import React from "react";
import { Zap, Cpu } from "lucide-react";

export const GpuTelemetryPage: React.FC = () => {
  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur-md">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Zap className="h-6 w-6 text-amber-400" />
            GPU & PCIe Bus Hardware Telemetry
          </h2>
          <p className="text-xs text-slate-400 mt-1">Detailed hardware vitals, CUDA memory fragmentation ratio, and PCIe Gen4 x16 transfer bandwidth.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-3">
          <span className="text-xs text-slate-400 font-semibold">PCIe Gen4 x16 Bus Speed</span>
          <div className="text-2xl font-extrabold text-white font-mono">31.5 GB/s</div>
          <p className="text-[11px] text-slate-500">Peak bi-directional transfer speed</p>
        </div>

        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-3">
          <span className="text-xs text-slate-400 font-semibold">Gen4 NVMe I/O Bandwidth</span>
          <div className="text-2xl font-extrabold text-cyan-400 font-mono">7.0 GB/s</div>
          <p className="text-[11px] text-slate-500">Cold 4-bit block read/write speed</p>
        </div>

        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-3">
          <span className="text-xs text-slate-400 font-semibold">Memory Fragmentation Ratio</span>
          <div className="text-2xl font-extrabold text-emerald-400 font-mono">2.1%</div>
          <p className="text-[11px] text-slate-500">Virtual block paging optimization</p>
        </div>
      </div>

      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-6 space-y-4">
        <h3 className="text-sm font-bold text-white flex items-center gap-2">
          <Cpu className="h-4 w-4 text-indigo-400" />
          NVIDIA RTX / A100 VRAM Timeline Monitor
        </h3>

        <div className="h-48 bg-slate-950 rounded-xl border border-slate-800 flex items-center justify-center font-mono text-xs text-slate-500">
          [Live GPU VRAM & PCIe Bus Telemetry Chart Rendered Here]
        </div>
      </div>
    </div>
  );
};
