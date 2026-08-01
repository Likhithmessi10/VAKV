import React, { useState, useEffect } from "react";
import { Layers, PlayCircle, PlusCircle, RefreshCw, FileSpreadsheet } from "lucide-react";
import type { Experiment, ExperimentRun } from "../../types";

export const ExperimentsPage: React.FC = () => {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [selectedExp, setSelectedExp] = useState<string | null>(null);
  const [runs, setRuns] = useState<ExperimentRun[]>([]);
  const [loading, setLoading] = useState<boolean>(true);

  // Form State
  const [name, setName] = useState<string>("Custom VAKV Long Context Trial");
  const [workload, setWorkload] = useState<string>("needle_haystack");
  const [execMode, setExecMode] = useState<string>("VAKV");
  const [model, setModel] = useState<string>("Llama 3.2 3B Instruct");

  const fetchExperiments = async () => {
    try {
      const res = await fetch("http://127.0.0.1:8000/api/experiments/list");
      if (res.ok) {
        const data: Experiment[] = await res.json();
        setExperiments(data);
        if (data.length > 0 && !selectedExp) {
          setSelectedExp(data[0].id);
        }
      }
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const fetchRuns = async (expId: string) => {
    try {
      const res = await fetch(`http://127.0.0.1:8000/api/experiments/${expId}`);
      if (res.ok) {
        const data = await res.json();
        setRuns(data.runs || []);
      }
    } catch (e) {
      console.error(e);
    }
  };

  useEffect(() => {
    fetchExperiments();
  }, []);

  useEffect(() => {
    if (selectedExp) {
      fetchRuns(selectedExp);
    }
  }, [selectedExp]);

  const handleCreate = async () => {
    try {
      const res = await fetch("http://127.0.0.1:8000/api/experiments/create", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          workload_type: workload,
          execution_mode: execMode,
          model_name: model,
          gpu_vram_limit_mb: 8192.0,
          host_ram_limit_mb: 32768.0
        })
      });
      if (res.ok) {
        const newExp = await res.json();
        // Run experiment
        await fetch(`http://127.0.0.1:8000/api/experiments/${newExp.id}/run`, { method: "POST" });
        await fetchExperiments();
        setSelectedExp(newExp.id);
      }
    } catch (e) {
      console.error("Error creating experiment", e);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur-md">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Layers className="h-6 w-6 text-indigo-400" />
            Experiment Manager & Empirical Database
          </h2>
          <p className="text-xs text-slate-400 mt-1">Create, execute, and store reproducible experimental trials for IEEE paper generation.</p>
        </div>
        <button onClick={fetchExperiments} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs flex items-center gap-1.5">
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Sync Database
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Create Experiment Panel */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-4">
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <PlusCircle className="h-4 w-4 text-cyan-400" />
            Create Controlled Experiment
          </h3>

          <div className="space-y-3 text-xs">
            <div>
              <label className="text-slate-400 block mb-1">Experiment Name</label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl p-2.5 text-slate-200 focus:outline-none focus:border-indigo-500"
              />
            </div>

            <div>
              <label className="text-slate-400 block mb-1">Target Model</label>
              <select
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl p-2.5 text-slate-200 focus:outline-none focus:border-indigo-500"
              >
                <option value="Llama 3.2 1B Instruct">Llama 3.2 1B Instruct</option>
                <option value="Llama 3.2 3B Instruct">Llama 3.2 3B Instruct</option>
                <option value="Qwen2.5 1.5B Instruct">Qwen2.5 1.5B Instruct</option>
                <option value="Qwen2.5 3B Instruct">Qwen2.5 3B Instruct</option>
                <option value="Phi-3.5 Mini">Phi-3.5 Mini</option>
                <option value="Mistral 7B Instruct v0.3">Mistral 7B Instruct v0.3</option>
              </select>
            </div>

            <div>
              <label className="text-slate-400 block mb-1">Workload Benchmark</label>
              <select
                value={workload}
                onChange={(e) => setWorkload(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl p-2.5 text-slate-200 focus:outline-none focus:border-indigo-500"
              >
                <option value="needle_haystack">Needle in a Haystack</option>
                <option value="longbench">LongBench Suite</option>
                <option value="ruler">RULER Benchmark</option>
                <option value="synthetic_long_conv">Synthetic Long Conversation</option>
                <option value="agentbench">AgentBench Tool Use</option>
              </select>
            </div>

            <div>
              <label className="text-slate-400 block mb-1">Execution Mode</label>
              <select
                value={execMode}
                onChange={(e) => setExecMode(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl p-2.5 text-slate-200 focus:outline-none focus:border-indigo-500"
              >
                <option value="VAKV">Mode B: VAKV Runtime (AMVM)</option>
                <option value="BASELINE">Mode A: Standard Inference Baseline</option>
              </select>
            </div>

            <button
              onClick={handleCreate}
              className="w-full py-2.5 mt-2 rounded-xl bg-gradient-to-r from-indigo-600 to-cyan-600 text-white font-semibold flex items-center justify-center gap-2 hover:opacity-90 transition"
            >
              <PlayCircle className="h-4 w-4" /> Run & Save Experiment
            </button>
          </div>
        </div>

        {/* Experiment History & Run Table */}
        <div className="lg:col-span-2 space-y-4">
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-4">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <FileSpreadsheet className="h-4 w-4 text-emerald-400" />
              Recorded Trials ({experiments.length})
            </h3>

            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left text-slate-300">
                <thead className="bg-slate-950 text-slate-400 font-mono uppercase text-[10px]">
                  <tr>
                    <th className="p-2.5">Exp ID</th>
                    <th className="p-2.5">Name</th>
                    <th className="p-2.5">Workload</th>
                    <th className="p-2.5">Model</th>
                    <th className="p-2.5">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800">
                  {experiments.map((exp) => (
                    <tr
                      key={exp.id}
                      onClick={() => setSelectedExp(exp.id)}
                      className={`cursor-pointer transition hover:bg-slate-800/50 ${selectedExp === exp.id ? "bg-indigo-500/10 border-l-2 border-indigo-500" : ""}`}
                    >
                      <td className="p-2.5 font-mono text-indigo-400">{exp.id}</td>
                      <td className="p-2.5 font-semibold text-white">{exp.name}</td>
                      <td className="p-2.5 capitalize">{exp.workload_type}</td>
                      <td className="p-2.5 font-mono text-slate-400">{exp.model_name}</td>
                      <td className="p-2.5">
                        <span className="bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 px-2 py-0.5 rounded text-[10px] font-bold">
                          {exp.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Runs Detail Card */}
          {selectedExp && (
            <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-3">
              <h4 className="text-xs font-bold text-slate-300 font-mono">Runs for `{selectedExp}` ({runs.length})</h4>
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] text-slate-300">
                  <thead className="bg-slate-950 text-slate-400 font-mono text-[9px] uppercase">
                    <tr>
                      <th className="p-2">Context</th>
                      <th className="p-2">TTFT</th>
                      <th className="p-2">TPOT</th>
                      <th className="p-2">Throughput</th>
                      <th className="p-2">VRAM Peak</th>
                      <th className="p-2">Hit Rate</th>
                      <th className="p-2">Accuracy</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {runs.map((r) => (
                      <tr key={r.id}>
                        <td className="p-2 font-mono text-cyan-400">{r.context_tokens} t</td>
                        <td className="p-2">{r.ttft_ms} ms</td>
                        <td className="p-2">{r.tpot_ms} ms</td>
                        <td className="p-2 font-mono text-emerald-400">{r.throughput_tps} tok/s</td>
                        <td className="p-2 font-mono text-amber-400">{r.peak_vram_mb} MB</td>
                        <td className="p-2 font-mono text-indigo-400">{r.cache_hit_rate}%</td>
                        <td className="p-2 font-mono text-emerald-400">{r.retrieval_accuracy}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
