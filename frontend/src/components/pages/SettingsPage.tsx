import React, { useState } from "react";
import { Settings, Save, Cpu, Server } from "lucide-react";

export const SettingsPage: React.FC = () => {
  const [vramLimit, setVramLimit] = useState<number>(8192);
  const [ramLimit, setRamLimit] = useState<number>(32768);
  const [pcieBandwidth, setPcieBandwidth] = useState<number>(31.5);
  const [saved, setSaved] = useState<boolean>(false);

  const handleSave = () => {
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur-md">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Settings className="h-6 w-6 text-slate-400" />
            Hardware & Platform Settings
          </h2>
          <p className="text-xs text-slate-400 mt-1">Configure hardware limits, bus bandwidth simulation, and API credentials.</p>
        </div>
        <button
          onClick={handleSave}
          className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold flex items-center gap-1.5 transition"
        >
          <Save className="h-4 w-4" /> {saved ? "Saved Configuration!" : "Save Settings"}
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-4">
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <Cpu className="h-4 w-4 text-cyan-400" />
            GPU & Hardware Limit Allocation
          </h3>
          <div className="space-y-3 text-xs">
            <div>
              <label className="text-slate-400 block mb-1">GPU VRAM Cap (MB)</label>
              <input
                type="number"
                value={vramLimit}
                onChange={(e) => setVramLimit(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl p-2.5 text-slate-200 focus:outline-none focus:border-indigo-500"
              />
            </div>
            <div>
              <label className="text-slate-400 block mb-1">Host System DRAM Limit (MB)</label>
              <input
                type="number"
                value={ramLimit}
                onChange={(e) => setRamLimit(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl p-2.5 text-slate-200 focus:outline-none focus:border-indigo-500"
              />
            </div>
          </div>
        </div>

        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-4">
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <Server className="h-4 w-4 text-emerald-400" />
            PCIe Bus Bandwidth Simulation
          </h3>
          <div className="space-y-3 text-xs">
            <div>
              <label className="text-slate-400 block mb-1">PCIe Bus Bandwidth (GB/s)</label>
              <input
                type="number"
                step="0.5"
                value={pcieBandwidth}
                onChange={(e) => setPcieBandwidth(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl p-2.5 text-slate-200 focus:outline-none focus:border-indigo-500"
              />
            </div>
            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 text-[11px] text-slate-400">
              PCIe Gen4 x16 default: ~31.5 GB/s. Used to model page transfer latency L_PCIe.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
