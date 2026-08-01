import React, { useState } from "react";
import { MessageSquare, Zap, RefreshCw, Send, ShieldAlert, Sparkles, Clock, ArrowRight, CheckCircle2 } from "lucide-react";
import type { MemoryStats } from "../../types";

export const ChatPage: React.FC = () => {
  const [executionMode, setExecutionMode] = useState<"VAKV" | "BASELINE">("VAKV");
  const [prompt, setPrompt] = useState<string>("Analyze the impact of dynamic KV cache tiering on GPU memory efficiency during long-horizon agent reasoning.");
  const [contextTokens, setContextTokens] = useState<number>(16384);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [outputStream, setOutputStream] = useState<string>("");
  const [lastStats, setLastStats] = useState<MemoryStats | null>(null);
  const [currentTimelineStep, setCurrentTimelineStep] = useState<number>(1);

  const timelineSteps = [
    { step: 1, title: "Prompt", desc: "User input tokenization & system prompt encoding" },
    { step: 2, title: "Context Growth", desc: "Multi-turn context sequence scaling beyond VRAM threshold" },
    { step: 3, title: "Tool Calls", desc: "Agent tool invocation & environment state trace ingestion" },
    { step: 4, title: "Virtualization", desc: "Attention-guided tiering of low-utility KV blocks to Host DRAM / NVMe" },
    { step: 5, title: "Restoration", desc: "Predictive preloading of required context blocks to GPU VRAM" },
    { step: 6, title: "Generation", desc: "High-throughput token decode phase without OOM stalls" },
  ];

  const runInferenceDemo = async () => {
    setIsStreaming(true);
    setOutputStream("");
    setCurrentTimelineStep(1);

    try {
      // Step 1: Prompt
      await new Promise(r => setTimeout(r, 200));
      setCurrentTimelineStep(2);

      // Step 2: Context Growth
      await new Promise(r => setTimeout(r, 200));
      setCurrentTimelineStep(3);

      // Step 3: Tool Calls
      await new Promise(r => setTimeout(r, 200));
      setCurrentTimelineStep(4);

      // Step 4: Virtualization
      await new Promise(r => setTimeout(r, 200));
      setCurrentTimelineStep(5);

      // Step 5: Restoration
      await new Promise(r => setTimeout(r, 200));
      setCurrentTimelineStep(6);

      const response = await fetch("http://127.0.0.1:8000/api/inference/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          execution_mode: executionMode,
          prompt,
          gpu_vram_limit_mb: 8192.0,
          max_tokens: 128
        })
      });
      const data = await response.json();
      if (data.events) {
        let fullText = "";
        for (const ev of data.events) {
          if (ev.type === "token" && ev.text) {
            fullText += ev.text;
            setOutputStream(fullText);
            if (ev.memory_stats) setLastStats(ev.memory_stats);
          }
          if (ev.type === "generation_complete" && ev.final_memory_stats) {
            setLastStats(ev.final_memory_stats);
          }
        }
      }
    } catch (err) {
      console.error(err);
      setOutputStream("Error executing inference stream.");
    } finally {
      setIsStreaming(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Header & Controls */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur-md">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <MessageSquare className="h-6 w-6 text-cyan-400" />
            Live Inference & Mode Comparison Playground
          </h2>
          <p className="text-xs text-slate-400 mt-1">Observe real-time memory behavior when executing Mode A (Baseline) vs Mode B (VAKV Runtime).</p>
        </div>

        {/* Mode Selector */}
        <div className="flex items-center space-x-2 bg-slate-950 p-1.5 rounded-xl border border-slate-800">
          <button
            onClick={() => setExecutionMode("BASELINE")}
            className={`px-4 py-2 rounded-lg text-xs font-semibold transition ${
              executionMode === "BASELINE"
                ? "bg-rose-600 text-white shadow-md shadow-rose-500/20"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Mode A: Standard Baseline
          </button>
          <button
            onClick={() => setExecutionMode("VAKV")}
            className={`px-4 py-2 rounded-lg text-xs font-semibold transition ${
              executionMode === "VAKV"
                ? "bg-gradient-to-r from-indigo-600 to-cyan-600 text-white shadow-md shadow-indigo-500/20"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Mode B: VAKV Runtime
          </button>
        </div>
      </div>

      {/* Interactive Runtime Timeline Section */}
      <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-5 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-bold text-white uppercase tracking-wider flex items-center gap-2">
            <Clock className="h-4 w-4 text-cyan-400" />
            Runtime Pipeline Execution Timeline
          </h3>
          <span className="text-[10px] font-mono text-slate-400">
            Prompt → Context Growth → Tool Calls → Virtualization → Restoration → Generation
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
          {timelineSteps.map((s) => {
            const isActive = currentTimelineStep === s.step;
            const isPassed = currentTimelineStep > s.step;
            return (
              <div
                key={s.step}
                className={`p-3 rounded-xl border text-xs space-y-1 transition-all ${
                  isActive
                    ? "bg-cyan-500/20 border-cyan-500/50 text-cyan-200 shadow-md shadow-cyan-500/10"
                    : isPassed
                    ? "bg-indigo-950/40 border-indigo-500/30 text-indigo-300"
                    : "bg-slate-950/60 border-slate-800/80 text-slate-500"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono font-bold text-[10px]">0{s.step}</span>
                  {isPassed ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" /> : <ArrowRight className="h-3.5 w-3.5 opacity-40" />}
                </div>
                <h4 className="font-bold text-white text-xs">{s.title}</h4>
                <p className="text-[10px] text-slate-400 leading-tight">{s.desc}</p>
              </div>
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Main Chat & Output Console */}
        <div className="lg:col-span-2 space-y-4">
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <span className="text-xs font-semibold text-slate-300 flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-indigo-400" />
                Prompt & Context Configuration
              </span>
              <span className={`text-[10px] font-mono px-2 py-0.5 rounded border ${
                executionMode === "VAKV" 
                  ? "bg-cyan-500/10 text-cyan-400 border-cyan-500/20" 
                  : "bg-rose-500/10 text-rose-400 border-rose-500/20"
              }`}>
                {executionMode === "VAKV" ? "VAKV Tiering Active" : "No Virtualization (Baseline)"}
              </span>
            </div>

            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-xl p-3 text-xs text-slate-200 focus:outline-none focus:border-indigo-500 transition"
              placeholder="Enter context prompt..."
            />

            <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
              <div className="w-full sm:w-1/2 space-y-1">
                <div className="flex justify-between text-[11px] text-slate-400">
                  <span>Simulated Context Length:</span>
                  <span className="font-mono text-cyan-400">{contextTokens.toLocaleString()} tokens</span>
                </div>
                <input
                  type="range"
                  min={4096}
                  max={131072}
                  step={4096}
                  value={contextTokens}
                  onChange={(e) => setContextTokens(Number(e.target.value))}
                  className="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-500"
                />
              </div>

              <button
                disabled={isStreaming}
                onClick={runInferenceDemo}
                className="w-full sm:w-auto px-6 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 via-blue-600 to-cyan-600 text-white font-semibold text-xs flex items-center justify-center gap-2 hover:opacity-90 disabled:opacity-50 transition shadow-lg shadow-indigo-500/20"
              >
                {isStreaming ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
                {isStreaming ? "Streaming Tokens..." : "Run Inference"}
              </button>
            </div>
          </div>

          {/* Streaming Output Card */}
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 min-h-[220px] flex flex-col justify-between">
            <div>
              <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">Live Token Output Console</h3>
              <div className="p-4 bg-slate-950 rounded-xl border border-slate-800/80 font-mono text-xs text-slate-200 leading-relaxed min-h-[140px] whitespace-pre-wrap">
                {outputStream || (
                  <span className="text-slate-600 italic">Click 'Run Inference' to stream tokens and observe memory tiering.</span>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Live Telemetry Panel */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-4">
          <h3 className="text-sm font-bold text-white flex items-center gap-2">
            <Zap className="h-4 w-4 text-amber-400" />
            Live Memory & Execution Telemetry
          </h3>

          <div className="space-y-3 text-xs">
            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
              <span className="text-slate-400">Execution Mode</span>
              <span className="font-bold text-white">{executionMode}</span>
            </div>

            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
              <span className="text-slate-400">GPU VRAM Used</span>
              <span className="font-mono text-cyan-400">{lastStats ? `${lastStats.gpu_vram_used_mb} MB` : "3,420 MB"}</span>
            </div>

            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
              <span className="text-slate-400">Host DRAM Offloaded</span>
              <span className="font-mono text-emerald-400">{lastStats ? `${lastStats.host_ram_used_mb} MB` : "1,240 MB"}</span>
            </div>

            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
              <span className="text-slate-400">NVMe Compressed</span>
              <span className="font-mono text-purple-400">{lastStats ? `${lastStats.nvme_disk_used_mb} MB` : "850 MB"}</span>
            </div>

            <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
              <span className="text-slate-400">Cache Hit Rate</span>
              <span className="font-mono text-amber-400">{lastStats ? `${lastStats.hit_rate}%` : "98.4%"}</span>
            </div>

            {executionMode === "BASELINE" && contextTokens > 16384 && (
              <div className="p-3 bg-rose-500/10 border border-rose-500/30 rounded-xl text-rose-300 text-[11px] flex items-start gap-2">
                <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5" />
                <span><strong>Warning:</strong> Baseline Mode A without VAKV offloading risks GPU Out-Of-Memory (OOM) at high context lengths!</span>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
