import React, { useState } from "react";
import { Database, ArrowDown, ArrowUp, RefreshCw, Cpu, Server, HardDrive } from "lucide-react";

export const MemoryVisualizationPage: React.FC = () => {
  const [animating, setAnimating] = useState<boolean>(true);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur-md">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Database className="h-6 w-6 text-purple-400" />
            Animated Memory Movement & Tiering Visualizer
          </h2>
          <p className="text-xs text-slate-400 mt-1">Real-time simulation of virtual KV cache page tiering across VRAM, DRAM, and 4-bit NVMe storage.</p>
        </div>
        <button
          onClick={() => setAnimating(!animating)}
          className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium flex items-center gap-1.5"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${animating ? "animate-spin" : ""}`} /> Toggle Movement
        </button>
      </div>

      {/* Hierarchical Tiering Animation Diagram */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-8 space-y-8">
        {/* Tier 1: GPU VRAM */}
        <div className="relative p-6 bg-slate-950/80 rounded-2xl border border-cyan-500/30 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-3">
              <div className="p-2.5 bg-cyan-500/20 text-cyan-400 rounded-xl border border-cyan-500/30">
                <Cpu className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-white">Tier 1: GPU VRAM (Hot Tier)</h3>
                <p className="text-[11px] text-slate-400">Zero latency, active attention blocks (0-5ms)</p>
              </div>
            </div>
            <span className="font-mono text-xs font-bold text-cyan-400 bg-cyan-500/10 px-3 py-1 rounded-lg border border-cyan-500/20">
              Active Context: 4,096 tokens
            </span>
          </div>

          <div className="grid grid-cols-8 gap-2 pt-2">
            {Array.from({ length: 16 }).map((_, i) => (
              <div
                key={i}
                className={`h-8 rounded-lg border flex items-center justify-center font-mono text-[10px] font-bold ${
                  i < 10
                    ? "bg-cyan-500/20 border-cyan-500/40 text-cyan-300 shadow-sm shadow-cyan-500/20"
                    : "bg-slate-900 border-slate-800 text-slate-600"
                } ${animating && i < 10 ? "animate-pulse" : ""}`}
              >
                Blk_{i}
              </div>
            ))}
          </div>
        </div>

        {/* Arrow Down: Offload */}
        <div className="flex items-center justify-center space-x-4 text-slate-500">
          <div className="h-px bg-slate-800 flex-1"></div>
          <div className="flex items-center gap-2 text-xs font-mono text-emerald-400 bg-slate-950 px-4 py-1.5 rounded-full border border-slate-800">
            <ArrowDown className={`h-4 w-4 ${animating ? "animate-bounce" : ""}`} /> PCIe Gen4 Multi-Turn Offload (31.5 GB/s)
          </div>
          <div className="h-px bg-slate-800 flex-1"></div>
        </div>

        {/* Tier 2: Host DRAM */}
        <div className="relative p-6 bg-slate-950/80 rounded-2xl border border-emerald-500/30 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-3">
              <div className="p-2.5 bg-emerald-500/20 text-emerald-400 rounded-xl border border-emerald-500/30">
                <Server className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-white">Tier 2: Host System DRAM (Warm Tier)</h3>
                <p className="text-[11px] text-slate-400">Medium latency, predictive prefetch staging (~12ms)</p>
              </div>
            </div>
            <span className="font-mono text-xs font-bold text-emerald-400 bg-emerald-500/10 px-3 py-1 rounded-lg border border-emerald-500/20">
              Virtualized Context: 16,384 tokens
            </span>
          </div>

          <div className="grid grid-cols-8 gap-2 pt-2">
            {Array.from({ length: 16 }).map((_, i) => (
              <div
                key={i}
                className={`h-8 rounded-lg border flex items-center justify-center font-mono text-[10px] font-bold ${
                  i < 12
                    ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-300"
                    : "bg-slate-900 border-slate-800 text-slate-600"
                }`}
              >
                Warm_{i}
              </div>
            ))}
          </div>
        </div>

        {/* Arrow Down: Compression */}
        <div className="flex items-center justify-center space-x-4 text-slate-500">
          <div className="h-px bg-slate-800 flex-1"></div>
          <div className="flex items-center gap-2 text-xs font-mono text-purple-400 bg-slate-950 px-4 py-1.5 rounded-full border border-slate-800">
            <ArrowDown className={`h-4 w-4 ${animating ? "animate-bounce" : ""}`} /> 4-bit Compression & NVMe Offload
          </div>
          <div className="h-px bg-slate-800 flex-1"></div>
        </div>

        {/* Tier 3: Cold NVMe */}
        <div className="relative p-6 bg-slate-950/80 rounded-2xl border border-purple-500/30 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-3">
              <div className="p-2.5 bg-purple-500/20 text-purple-400 rounded-xl border border-purple-500/30">
                <HardDrive className="h-5 w-5" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-white">Tier 3: 4-bit Compressed NVMe Storage (Cold Tier)</h3>
                <p className="text-[11px] text-slate-400">75% space reduction, long-horizon dialogue history (~45ms)</p>
              </div>
            </div>
            <span className="font-mono text-xs font-bold text-purple-400 bg-purple-500/10 px-3 py-1 rounded-lg border border-purple-500/20">
              Restored Context: 100% Verified
            </span>
          </div>

          <div className="grid grid-cols-8 gap-2 pt-2">
            {Array.from({ length: 16 }).map((_, i) => (
              <div
                key={i}
                className="h-8 rounded-lg bg-purple-500/20 border border-purple-500/40 text-purple-300 flex items-center justify-center font-mono text-[10px] font-bold"
              >
                NVMe_{i}
              </div>
            ))}
          </div>
        </div>

        {/* Restoration Arrow */}
        <div className="flex items-center justify-center">
          <div className="flex items-center gap-2 text-xs font-mono text-cyan-400 bg-slate-950 px-6 py-2 rounded-xl border border-cyan-500/30">
            <ArrowUp className={`h-4 w-4 ${animating ? "animate-pulse" : ""}`} /> Attention-Guided Predictive Restoration to GPU VRAM
          </div>
        </div>
      </div>
    </div>
  );
};
