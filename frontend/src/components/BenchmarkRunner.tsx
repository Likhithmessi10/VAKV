import React, { useState, useEffect } from "react";
import { Play, BarChart2, RefreshCw } from "lucide-react";
import { createExperiment, runExperiment, listExperiments, getExperimentDetails } from "../services/api";
import type { Experiment, ExperimentRun } from "../types";

export const BenchmarkRunner: React.FC = () => {
  const [name, setName] = useState("AMVM vs Baselines Long-Horizon Evaluation");
  const [policy, setPolicy] = useState("AMVM");
  const [workload, setWorkload] = useState("needle_haystack");
  const [vramCap, setVramCap] = useState(8192);

  const [isRunning, setIsRunning] = useState(false);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [selectedExp, setSelectedExp] = useState<{ experiment: Experiment; runs: ExperimentRun[] } | null>(null);

  useEffect(() => {
    fetchExperiments();
  }, []);

  const fetchExperiments = async () => {
    try {
      const data = await listExperiments();
      setExperiments(data);
      if (data.length > 0 && !selectedExp) {
        loadDetails(data[0].id);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const loadDetails = async (id: string) => {
    try {
      const res = await getExperimentDetails(id);
      setSelectedExp(res);
    } catch (err) {
      console.error(err);
    }
  };

  const handleLaunch = async () => {
    setIsRunning(true);
    try {
      const newExp = await createExperiment({
        name: name,
        description: `Automated ${workload} benchmark evaluation of ${policy} policy.`,
        policy: policy,
        workload_type: workload,
        gpu_vram_limit_mb: vramCap
      });

      await runExperiment(newExp.id);
      await fetchExperiments();
      await loadDetails(newExp.id);
    } catch (err) {
      console.error(err);
    } finally {
      setIsRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
        <h2 className="text-lg font-bold text-white mb-2 flex items-center gap-2">
          <BarChart2 className="h-5 w-5 text-indigo-400" /> Automated Benchmark Suite Runner
        </h2>
        <p className="text-xs text-slate-400 mb-6">
          Execute controlled empirical experiments across memory virtualization policies. All output metrics and telemetry are stored in the database.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-6">
          <div>
            <label className="block text-xs text-slate-400 mb-1 font-medium">Experiment Name:</label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3 py-2 text-xs text-white"
            />
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1 font-medium">Workload Suite:</label>
            <select
              value={workload}
              onChange={(e) => setWorkload(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 text-white text-xs rounded-xl px-3 py-2 font-semibold"
            >
              <option value="needle_haystack">Needle in a Haystack (4k - 128k context)</option>
              <option value="multi_turn_agent">Multi-Turn Agent Trace (50 Steps)</option>
              <option value="concurrency_stress">Concurrency Stress Test (1 to 32 Sessions)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1 font-medium">Memory Policy:</label>
            <select
              value={policy}
              onChange={(e) => setPolicy(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 text-white text-xs rounded-xl px-3 py-2 font-semibold"
            >
              <option value="AMVM">AMVM (Proposed Adaptive Virtual Middleware)</option>
              <option value="LRU_TIERED">LRU Tiered Offloading</option>
              <option value="PAGED_ATTENTION">PagedAttention (vLLM GPU Only)</option>
              <option value="UNPAGED">Unpaged Dense Baseline</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1 font-medium">VRAM Limit (MB):</label>
            <input
              type="number"
              value={vramCap}
              onChange={(e) => setVramCap(Number(e.target.value))}
              className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3 py-2 text-xs text-white"
            />
          </div>
        </div>

        <button
          onClick={handleLaunch}
          disabled={isRunning}
          className="w-full bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 disabled:opacity-50 text-white font-semibold py-3 px-4 rounded-xl text-xs flex items-center justify-center space-x-2 shadow-lg shadow-indigo-500/20 transition-all"
        >
          {isRunning ? (
            <>
              <div className="h-4 w-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
              <span>Executing Benchmark Suite...</span>
            </>
          ) : (
            <>
              <Play className="h-4 w-4 fill-white" />
              <span>Launch Experiment & Store Empirical Runs</span>
            </>
          )}
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider">Experiment History</h3>
            <button onClick={fetchExperiments} className="text-slate-400 hover:text-white">
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="space-y-2 max-h-[350px] overflow-y-auto pr-1">
            {experiments.map((exp) => (
              <div
                key={exp.id}
                onClick={() => loadDetails(exp.id)}
                className={`p-3 rounded-xl border text-xs cursor-pointer transition ${
                  selectedExp?.experiment.id === exp.id
                    ? "border-indigo-500 bg-indigo-950/20 text-white"
                    : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
                }`}
              >
                <div className="flex justify-between items-center mb-1">
                  <span className="font-bold text-white truncate">{exp.name}</span>
                  <span className="text-[10px] px-2 py-0.5 rounded font-mono bg-indigo-500/10 text-indigo-400">
                    {exp.policy}
                  </span>
                </div>
                <div className="flex justify-between text-[11px] text-slate-500">
                  <span>Workload: {exp.workload_type}</span>
                  <span className="text-emerald-400 font-mono">{exp.status}</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="md:col-span-2 bg-slate-900 border border-slate-800 rounded-2xl p-5">
          {selectedExp ? (
            <div>
              <div className="flex items-center justify-between mb-4 border-b border-slate-800 pb-3">
                <div>
                  <h3 className="text-sm font-bold text-white">{selectedExp.experiment.name}</h3>
                  <p className="text-xs text-slate-400 font-mono">ID: {selectedExp.experiment.id} | Workload: {selectedExp.experiment.workload_type}</p>
                </div>
                <span className="px-2.5 py-1 bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-xs font-mono rounded-lg">
                  {selectedExp.runs.length} Empirical Runs
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-950 text-slate-400 border-b border-slate-800 font-mono">
                    <tr>
                      <th className="p-2.5">Run #</th>
                      <th className="p-2.5">Context</th>
                      <th className="p-2.5">TTFT (ms)</th>
                      <th className="p-2.5">TPOT (ms)</th>
                      <th className="p-2.5">Throughput</th>
                      <th className="p-2.5">Peak VRAM</th>
                      <th className="p-2.5">Hit Rate</th>
                      <th className="p-2.5">Accuracy</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 text-slate-300 font-mono">
                    {selectedExp.runs.map((r) => (
                      <tr key={r.id} className="hover:bg-slate-850">
                        <td className="p-2.5 font-bold">#{r.run_index}</td>
                        <td className="p-2.5">{r.context_tokens.toLocaleString()} tok</td>
                        <td className="p-2.5 text-indigo-400">{r.ttft_ms.toFixed(1)}</td>
                        <td className="p-2.5 text-emerald-400">{r.tpot_ms.toFixed(1)}</td>
                        <td className="p-2.5 text-blue-400">{r.throughput_tps.toFixed(1)} t/s</td>
                        <td className="p-2.5 text-purple-400">{r.peak_vram_mb.toFixed(0)} MB</td>
                        <td className="p-2.5 text-emerald-400">{r.cache_hit_rate.toFixed(1)}%</td>
                        <td className="p-2.5 font-bold text-amber-400">{r.retrieval_accuracy.toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-500 italic p-12 text-center">
              Select or launch an experiment to view empirical runs...
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
