import React, { useState } from "react";
import { Grid, Layers } from "lucide-react";

export const CacheVisualizationPage: React.FC = () => {
  const [selectedLayer, setSelectedLayer] = useState<number>(0);
  const layers = Array.from({ length: 32 }, (_, i) => i);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur-md">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Grid className="h-6 w-6 text-cyan-400" />
            Layer-Wise KV Cache & Page Allocation Monitor
          </h2>
          <p className="text-xs text-slate-400 mt-1">Inspect virtual block allocation across 32 transformer layers, eviction logs, and restoration events.</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Layer Selector */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-3">
          <h3 className="text-xs font-bold text-white uppercase tracking-wider flex items-center gap-2">
            <Layers className="h-4 w-4 text-indigo-400" />
            Transformer Layers
          </h3>
          <div className="grid grid-cols-4 gap-1.5 max-h-[360px] overflow-y-auto pr-1">
            {layers.map((l) => (
              <button
                key={l}
                onClick={() => setSelectedLayer(l)}
                className={`py-2 text-xs font-mono font-bold rounded-lg transition ${
                  selectedLayer === l
                    ? "bg-indigo-600 text-white shadow-sm shadow-indigo-500/20"
                    : "bg-slate-950 text-slate-400 hover:bg-slate-800"
                }`}
              >
                L{l}
              </button>
            ))}
          </div>
        </div>

        {/* Page Block Grid */}
        <div className="lg:col-span-3 bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div>
              <h3 className="text-sm font-bold text-white">Layer {selectedLayer} Virtual KV Page Table</h3>
              <p className="text-[11px] text-slate-400">16 Tokens per block, dynamic attention utility scoring</p>
            </div>
            <div className="flex items-center space-x-3 text-[10px] font-mono">
              <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded bg-cyan-500"></span> VRAM (Hot)</span>
              <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded bg-emerald-500"></span> DRAM (Warm)</span>
              <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded bg-purple-500"></span> NVMe (Cold)</span>
            </div>
          </div>

          {/* Block Matrix */}
          <div className="grid grid-cols-6 sm:grid-cols-8 md:grid-cols-12 gap-2 max-h-[280px] overflow-y-auto p-1">
            {Array.from({ length: 48 }).map((_, idx) => {
              const tier = idx % 3 === 0 ? "VRAM" : idx % 3 === 1 ? "DRAM" : "NVME";
              const bgColor = tier === "VRAM" ? "bg-cyan-500/20 border-cyan-500/40 text-cyan-300" : tier === "DRAM" ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-300" : "bg-purple-500/20 border-purple-500/40 text-purple-300";
              const score = (0.4 + (idx * 0.012) % 0.58).toFixed(2);
              return (
                <div key={idx} className={`p-2 rounded-xl border font-mono text-[10px] text-center space-y-1 ${bgColor}`}>
                  <span className="font-bold block">B_{idx}</span>
                  <span className="text-[9px] text-slate-400 block">U:{score}</span>
                </div>
              );
            })}
          </div>

          {/* Eviction & Restoration Event Log */}
          <div className="pt-3 border-t border-slate-800 space-y-2">
            <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider">Eviction & Restoration Log</h4>
            <div className="space-y-1.5 font-mono text-[11px]">
              <div className="p-2 bg-slate-950 rounded-lg text-emerald-400 border border-slate-800 flex justify-between">
                <span>[RESTORATION] Block B_14 preloaded to GPU VRAM for Turn 12</span>
                <span className="text-slate-500">0.012 ms</span>
              </div>
              <div className="p-2 bg-slate-950 rounded-lg text-purple-400 border border-slate-800 flex justify-between">
                <span>[EVICTION] Block B_03 (U:0.18) offloaded to 4-bit NVMe Storage</span>
                <span className="text-slate-500">0.045 ms</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
