import React, { useState } from "react";
import { RefreshCw } from "lucide-react";
import type { MemoryStats } from "../types";

interface MemoryGridVisualizerProps {
  stats: MemoryStats;
  onRefresh?: () => void;
}

export const MemoryGridVisualizer: React.FC<MemoryGridVisualizerProps> = ({ stats, onRefresh }) => {
  const [selectedBlock, setSelectedBlock] = useState<number | null>(null);

  const totalGridBlocks = 128;
  const gpuBlocksCount = Math.round((stats.gpu_blocks_used / (stats.gpu_blocks_max || 1)) * 64);
  const hostBlocksCount = Math.round((stats.host_blocks_used / (stats.host_blocks_max || 1)) * 48);
  const nvmeBlocksCount = Math.round((stats.nvme_blocks_used / (stats.nvme_blocks_max || 1)) * 16);

  const blocks = Array.from({ length: totalGridBlocks }).map((_, idx) => {
    let tier: "GPU" | "HOST" | "NVME" | "FREE" = "FREE";
    if (idx < gpuBlocksCount) tier = "GPU";
    else if (idx < gpuBlocksCount + hostBlocksCount) tier = "HOST";
    else if (idx < gpuBlocksCount + hostBlocksCount + nvmeBlocksCount) tier = "NVME";

    return {
      id: idx,
      tier,
      tokenRange: `${idx * 16} - ${(idx + 1) * 16}`,
      attnWeight: (0.3 + (idx % 7) * 0.1).toFixed(2),
      compressed: tier === "NVME"
    };
  });

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
      <div className="flex items-center justify-between mb-6">
        <div>
          <div className="flex items-center space-x-2">
            <h2 className="text-lg font-bold text-white">Hierarchical KV Cache Block Grid</h2>
            <span className="bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 text-xs px-2.5 py-0.5 rounded-full font-mono">
              Policy: {stats.policy}
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">Real-time physical page allocation across GPU VRAM, Host DRAM, and NVMe Storage</p>
        </div>

        <div className="flex items-center space-x-3">
          {onRefresh && (
            <button
              onClick={onRefresh}
              className="p-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 transition"
              title="Refresh Memory State"
            >
              <RefreshCw className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
        <div className="p-3 bg-blue-950/20 border border-blue-500/30 rounded-xl flex items-center space-x-3">
          <div className="h-3 w-3 rounded-full bg-blue-500 animate-pulse"></div>
          <div>
            <p className="text-xs text-slate-400">GPU VRAM (Hot)</p>
            <p className="text-sm font-bold text-white">{stats.gpu_vram_used_mb} MB / {stats.gpu_vram_max_mb} MB</p>
          </div>
        </div>

        <div className="p-3 bg-emerald-950/20 border border-emerald-500/30 rounded-xl flex items-center space-x-3">
          <div className="h-3 w-3 rounded-full bg-emerald-500"></div>
          <div>
            <p className="text-xs text-slate-400">Host DRAM (Warm)</p>
            <p className="text-sm font-bold text-white">{stats.host_ram_used_mb} MB</p>
          </div>
        </div>

        <div className="p-3 bg-purple-950/20 border border-purple-500/30 rounded-xl flex items-center space-x-3">
          <div className="h-3 w-3 rounded-full bg-purple-500"></div>
          <div>
            <p className="text-xs text-slate-400">NVMe Offload (Cold 4-bit)</p>
            <p className="text-sm font-bold text-white">{stats.nvme_disk_used_mb} MB</p>
          </div>
        </div>

        <div className="p-3 bg-slate-950/40 border border-slate-800 rounded-xl flex items-center space-x-3">
          <div className="h-3 w-3 rounded-full bg-slate-700"></div>
          <div>
            <p className="text-xs text-slate-400">Unallocated / Free</p>
            <p className="text-sm font-bold text-white">{128 - (gpuBlocksCount + hostBlocksCount + nvmeBlocksCount)} Blocks</p>
          </div>
        </div>
      </div>

      <div className="p-4 bg-slate-950/80 rounded-xl border border-slate-800/80 mb-6">
        <div className="grid grid-cols-8 md:grid-cols-16 gap-1.5">
          {blocks.map((blk) => {
            let bgClass = "bg-slate-800/40 border-slate-700/30";
            if (blk.tier === "GPU") bgClass = "bg-blue-500/80 border-blue-400 hover:bg-blue-400";
            else if (blk.tier === "HOST") bgClass = "bg-emerald-500/80 border-emerald-400 hover:bg-emerald-400";
            else if (blk.tier === "NVME") bgClass = "bg-purple-500/80 border-purple-400 hover:bg-purple-400";

            return (
              <div
                key={blk.id}
                onClick={() => setSelectedBlock(blk.id)}
                className={`h-6 rounded cursor-pointer transition-all duration-150 border ${bgClass} ${
                  selectedBlock === blk.id ? "ring-2 ring-white scale-110 z-10" : ""
                }`}
                title={`Block #${blk.id} | Tier: ${blk.tier} | Tokens: ${blk.tokenRange} | Attn: ${blk.attnWeight}`}
              />
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 pt-4 border-t border-slate-800 text-xs">
        <div>
          <span className="text-slate-400">Cache Hit Rate:</span>
          <span className="ml-2 font-bold text-emerald-400">{stats.hit_rate}%</span>
        </div>
        <div>
          <span className="text-slate-400">Page Swaps:</span>
          <span className="ml-2 font-bold text-indigo-400">{stats.page_swaps} count</span>
        </div>
        <div>
          <span className="text-slate-400">Swap Latency:</span>
          <span className="ml-2 font-bold text-amber-400">{stats.swap_latency_ms} ms</span>
        </div>
        <div>
          <span className="text-slate-400">Fragmentation Ratio:</span>
          <span className="ml-2 font-bold text-rose-400">{(stats.fragmentation_ratio * 100).toFixed(2)}%</span>
        </div>
      </div>
    </div>
  );
};
