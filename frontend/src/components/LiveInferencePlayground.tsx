import React, { useState } from "react";
import { Play, Sparkles, Zap, Cpu } from "lucide-react";
import type { MemoryStats } from "../types";

export const LiveInferencePlayground: React.FC = () => {
  const [prompt, setPrompt] = useState("Analyze the trade-offs of AMVM memory virtual paging for 64k token LLM agent contexts.");
  const [policy, setPolicy] = useState("AMVM");
  const [vramLimit, setVramLimit] = useState(8192);
  const [maxTokens, setMaxTokens] = useState(48);

  const [isGenerating, setIsGenerating] = useState(false);
  const [outputTokens, setOutputTokens] = useState("");
  const [ttftMs, setTtftMs] = useState<number | null>(null);
  const [avgTpotMs, setAvgTpotMs] = useState<number | null>(null);
  const [throughput, setThroughput] = useState<number | null>(null);
  const [liveMemory, setLiveMemory] = useState<MemoryStats | null>(null);

  const handleRunInference = () => {
    setIsGenerating(true);
    setOutputTokens("");
    setTtftMs(null);
    setAvgTpotMs(null);
    setThroughput(null);

    const ws = new WebSocket("ws://127.0.0.1:8000/api/inference/ws");

    ws.onopen = () => {
      ws.send(JSON.stringify({
        session_id: `demo_${Date.now()}`,
        policy: policy,
        prompt: prompt,
        gpu_vram_limit_mb: vramLimit,
        max_tokens: maxTokens
      }));
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);

      if (data.type === "prefill_complete") {
        setTtftMs(data.ttft_ms);
        setLiveMemory(data.memory_stats);
      } else if (data.type === "token") {
        setOutputTokens((prev) => prev + data.text);
        setLiveMemory(data.memory_stats);
      } else if (data.type === "generation_complete") {
        setAvgTpotMs(data.avg_tpot_ms);
        setThroughput(data.throughput_tps);
        setLiveMemory(data.final_memory_stats);
        setIsGenerating(false);
        ws.close();
      }
    };

    ws.onerror = (err) => {
      console.error("WebSocket error:", err);
      setIsGenerating(false);
    };
  };

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
        <div className="flex items-center justify-between mb-6">
          <div>
            <h2 className="text-lg font-bold text-white flex items-center gap-2">
              <Sparkles className="h-5 w-5 text-indigo-400" /> Live Agent Inference Playground
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Stream token generation while observing real-time AMVM page table swaps and KV cache tiering.
            </p>
          </div>

          <div className="flex items-center space-x-3">
            <label className="text-xs text-slate-400 font-medium">Memory Policy:</label>
            <select
              value={policy}
              onChange={(e) => setPolicy(e.target.value)}
              className="bg-slate-800 border border-slate-700 text-white text-xs rounded-xl px-3 py-2 font-semibold focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              <option value="AMVM">AMVM (Proposed Adaptive Tiering)</option>
              <option value="LRU_TIERED">LRU Tiered Memory</option>
              <option value="PAGED_ATTENTION">PagedAttention (GPU Only)</option>
              <option value="UNPAGED">Unpaged Dense Baseline</option>
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-4">
          <div className="md:col-span-2">
            <label className="block text-xs text-slate-400 mb-1 font-medium">Agent Instruction Prompt:</label>
            <textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              rows={3}
              className="w-full bg-slate-950 border border-slate-800 rounded-xl p-3 text-xs text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500 font-mono"
            />
          </div>

          <div className="space-y-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1 font-medium">GPU VRAM Cap (MB):</label>
              <input
                type="number"
                value={vramLimit}
                onChange={(e) => setVramLimit(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3 py-2 text-xs text-white font-mono"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-1 font-medium">Max Tokens:</label>
              <input
                type="number"
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-800 rounded-xl px-3 py-2 text-xs text-white font-mono"
              />
            </div>
          </div>
        </div>

        <button
          onClick={handleRunInference}
          disabled={isGenerating || !prompt}
          className="w-full bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 disabled:opacity-50 text-white font-semibold py-3 px-4 rounded-xl text-xs flex items-center justify-center space-x-2 shadow-lg shadow-indigo-500/20 transition-all"
        >
          {isGenerating ? (
            <>
              <div className="h-4 w-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
              <span>Streaming Agent Tokens...</span>
            </>
          ) : (
            <>
              <Play className="h-4 w-4 fill-white" />
              <span>Execute Live Inference Session</span>
            </>
          )}
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="md:col-span-2 bg-slate-950 border border-slate-800 rounded-2xl p-5">
          <div className="flex items-center justify-between mb-3 border-b border-slate-800/80 pb-3">
            <span className="text-xs font-bold text-slate-300 uppercase tracking-wider flex items-center gap-2">
              <Zap className="h-4 w-4 text-amber-400" /> Token Stream Console
            </span>
            <div className="flex items-center space-x-4 text-xs font-mono text-slate-400">
              {ttftMs && <span>TTFT: <strong className="text-indigo-400">{ttftMs} ms</strong></span>}
              {avgTpotMs && <span>TPOT: <strong className="text-emerald-400">{avgTpotMs} ms</strong></span>}
              {throughput && <span>Throughput: <strong className="text-blue-400">{throughput} tok/s</strong></span>}
            </div>
          </div>

          <div className="font-mono text-xs text-slate-200 leading-relaxed min-h-[160px] whitespace-pre-wrap bg-slate-900/60 p-4 rounded-xl border border-slate-800">
            {outputTokens || <span className="text-slate-600 italic">Click "Execute Live Inference Session" to stream tokens...</span>}
            {isGenerating && <span className="inline-block h-3 w-1.5 bg-indigo-500 ml-1 animate-pulse"></span>}
          </div>
        </div>

        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5">
          <h3 className="text-xs font-bold text-slate-300 uppercase tracking-wider mb-4 flex items-center gap-2">
            <Cpu className="h-4 w-4 text-indigo-400" /> Real-Time Memory Telemetry
          </h3>

          {liveMemory ? (
            <div className="space-y-3 text-xs">
              <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
                <span className="text-slate-400">GPU VRAM Usage</span>
                <span className="font-bold font-mono text-blue-400">{liveMemory.gpu_vram_used_mb} MB</span>
              </div>
              <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
                <span className="text-slate-400">Host System RAM</span>
                <span className="font-bold font-mono text-emerald-400">{liveMemory.host_ram_used_mb} MB</span>
              </div>
              <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
                <span className="text-slate-400">NVMe Cold Offload</span>
                <span className="font-bold font-mono text-purple-400">{liveMemory.nvme_disk_used_mb} MB</span>
              </div>
              <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
                <span className="text-slate-400">KV Cache Hit Rate</span>
                <span className="font-bold font-mono text-emerald-400">{liveMemory.hit_rate}%</span>
              </div>
              <div className="p-3 bg-slate-950 rounded-xl border border-slate-800 flex justify-between items-center">
                <span className="text-slate-400">Page Swaps / Latency</span>
                <span className="font-bold font-mono text-amber-400">{liveMemory.page_swaps} ({liveMemory.swap_latency_ms} ms)</span>
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-500 italic p-6 text-center">
              Telemetry will update live during token streaming...
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
