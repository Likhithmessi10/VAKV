import React, { useState, useEffect } from "react";
import { Settings, Cpu } from "lucide-react";
import { getConfigProfiles } from "../services/api";
import type { ConfigProfile } from "../types";

export const ConfigProfiles: React.FC = () => {
  const [profiles, setProfiles] = useState<ConfigProfile[]>([]);

  useEffect(() => {
    fetchProfiles();
  }, []);

  const fetchProfiles = async () => {
    try {
      const res = await getConfigProfiles();
      setProfiles(res);
    } catch (err) {
      console.error(err);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
        <h2 className="text-lg font-bold text-white mb-1 flex items-center gap-2">
          <Settings className="h-5 w-5 text-indigo-400" /> Memory Policy Configuration Profiles
        </h2>
        <p className="text-xs text-slate-400 mb-6">
          Pre-configured middleware memory profiles for research benchmarking and baseline comparisons.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {profiles.map((p) => (
            <div key={p.id} className="p-5 bg-slate-950 border border-slate-800 rounded-2xl relative hover:border-slate-700 transition">
              <div className="flex justify-between items-start mb-3">
                <div>
                  <h3 className="font-bold text-sm text-white">{p.name}</h3>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
                    Policy: {p.policy}
                  </span>
                </div>
                <div className="p-2 rounded-xl bg-slate-900 border border-slate-800">
                  <Cpu className="h-4 w-4 text-indigo-400" />
                </div>
              </div>

              <p className="text-xs text-slate-400 mb-4 leading-relaxed">{p.description}</p>

              <div className="grid grid-cols-2 gap-3 pt-3 border-t border-slate-800 text-xs font-mono">
                <div>
                  <span className="text-slate-500">GPU VRAM Cap:</span>
                  <p className="text-blue-400 font-bold">{p.gpu_vram_limit_mb} MB</p>
                </div>
                <div>
                  <span className="text-slate-500">Host DRAM Cap:</span>
                  <p className="text-emerald-400 font-bold">{p.host_ram_limit_mb} MB</p>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
