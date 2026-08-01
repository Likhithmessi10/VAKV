import React, { useState, useEffect } from "react";
import { Cpu, Download, CheckCircle, RefreshCw, HardDrive, Zap } from "lucide-react";
import type { ModelMetadata } from "../../types";

export const ModelManagerPage: React.FC = () => {
  const [models, setModels] = useState<ModelMetadata[]>([]);
  const [loading, setLoading] = useState<boolean>(true);

  const fetchModels = async () => {
    try {
      const res = await fetch("http://127.0.0.1:8000/api/models");
      if (res.ok) setModels(await res.json());
    } catch (e) {
      console.error("Failed fetching model list", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchModels();
    const interval = setInterval(fetchModels, 2000);
    return () => clearInterval(interval);
  }, []);

  const handleSwitch = async (modelId: string) => {
    try {
      await fetch(`http://127.0.0.1:8000/api/models/${modelId}/switch`, { method: "POST" });
      await fetchModels();
    } catch (e) {
      console.error("Failed switching model", e);
    }
  };

  const handleDownload = async (modelId: string) => {
    try {
      await fetch(`http://127.0.0.1:8000/api/models/${modelId}/download`, { method: "POST" });
      await fetchModels();
    } catch (e) {
      console.error("Failed initiating download", e);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur-md">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Cpu className="h-6 w-6 text-indigo-400" />
            Local Open-Source Model Manager
          </h2>
          <p className="text-xs text-slate-400 mt-1">Download from HuggingFace and hot-swap active LLMs without application restart.</p>
        </div>
        <button
          onClick={fetchModels}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium transition"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Sync Registry
        </button>
      </div>

      {/* Model Cards Catalog */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {models.map((model) => (
          <div
            key={model.id}
            className={`bg-slate-900/60 border rounded-2xl p-5 space-y-4 relative flex flex-col justify-between transition ${
              model.is_active ? "border-indigo-500/80 bg-slate-900/90 shadow-lg shadow-indigo-500/10" : "border-slate-800 hover:border-slate-700"
            }`}
          >
            <div>
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-400 font-mono">{model.hf_repo}</span>
                {model.is_active && (
                  <span className="bg-indigo-500/10 border border-indigo-500/30 text-indigo-400 text-[10px] font-bold px-2 py-0.5 rounded-full flex items-center gap-1">
                    <CheckCircle className="h-3 w-3" /> ACTIVE MODEL
                  </span>
                )}
              </div>

              <h3 className="text-base font-bold text-white mt-1">{model.name}</h3>

              <div className="grid grid-cols-2 gap-2 mt-4 text-xs">
                <div className="p-2.5 bg-slate-950/60 border border-slate-800 rounded-xl">
                  <span className="text-slate-500 block text-[10px]">Parameters</span>
                  <span className="font-bold text-slate-200 font-mono">{model.param_count_b}B</span>
                </div>
                <div className="p-2.5 bg-slate-950/60 border border-slate-800 rounded-xl">
                  <span className="text-slate-500 block text-[10px]">Context Length</span>
                  <span className="font-bold text-cyan-400 font-mono">{(model.context_length / 1024).toFixed(0)}k</span>
                </div>
                <div className="p-2.5 bg-slate-950/60 border border-slate-800 rounded-xl">
                  <span className="text-slate-500 block text-[10px]">VRAM Footprint</span>
                  <span className="font-bold text-emerald-400 font-mono">{model.vram_quant_mb} MB</span>
                </div>
                <div className="p-2.5 bg-slate-950/60 border border-slate-800 rounded-xl">
                  <span className="text-slate-500 block text-[10px]">Quantization</span>
                  <span className="font-bold text-amber-400 font-mono">{model.default_quantization}</span>
                </div>
              </div>

              {/* Progress bar if downloading */}
              {model.download_status === "downloading" && (
                <div className="mt-4 space-y-1">
                  <div className="flex justify-between text-[10px] text-slate-400">
                    <span>Downloading from HF...</span>
                    <span>{model.download_progress}%</span>
                  </div>
                  <div className="w-full bg-slate-800 rounded-full h-1.5 overflow-hidden">
                    <div className="bg-gradient-to-r from-blue-500 to-indigo-500 h-1.5 rounded-full" style={{ width: `${model.download_progress}%` }}></div>
                  </div>
                </div>
              )}
            </div>

            {/* Actions */}
            <div className="pt-2 border-t border-slate-800 flex items-center justify-between">
              <span className="text-[11px] text-slate-400 flex items-center gap-1 font-mono">
                <HardDrive className="h-3 w-3" /> {(model.total_size_mb / 1024).toFixed(1)} GB
              </span>

              {model.is_active ? (
                <span className="text-xs text-indigo-400 font-semibold flex items-center gap-1">
                  <Zap className="h-3.5 w-3.5" /> Hot Loaded
                </span>
              ) : model.download_status === "downloaded" ? (
                <button
                  onClick={() => handleSwitch(model.id)}
                  className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium transition"
                >
                  Activate Model
                </button>
              ) : model.download_status === "downloading" ? (
                <span className="text-xs text-amber-400 animate-pulse font-mono">Downloading...</span>
              ) : (
                <button
                  onClick={() => handleDownload(model.id)}
                  className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium flex items-center gap-1 transition"
                >
                  <Download className="h-3.5 w-3.5" /> Download
                </button>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
