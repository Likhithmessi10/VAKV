import React from "react";
import { Clock, MessageSquare, Wrench, Database, RefreshCw, Play } from "lucide-react";

export const RuntimeTimelinePage: React.FC = () => {
  const steps = [
    { title: "Conversation Turn", desc: "User inputs multi-turn dialogue or prompt with context growth", icon: MessageSquare, status: "completed", time: "Turn 1..5" },
    { title: "Tool Call Execution", desc: "Autonomous agent triggers external web search or Python tool call", icon: Wrench, status: "completed", time: "Turn 6" },
    { title: "Memory Virtualized", desc: "AMVM middleware assigns utility U(Bi) and offloads low-utility pages to NVMe", icon: Database, status: "completed", time: "Swap 0.04ms" },
    { title: "Predictive Restoration", desc: "Prefetch scheduler restores target context blocks to GPU VRAM ahead of time", icon: RefreshCw, status: "active", time: "Prefetch 0.01ms" },
    { title: "Continue Generation", desc: "LLM decodes next token with zero PCIe memory stalls and peak throughput", icon: Play, status: "pending", time: "44.4 tok/s" },
  ];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur-md">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <Clock className="h-6 w-6 text-amber-400" />
            Runtime Pipeline Timeline Visualizer
          </h2>
          <p className="text-xs text-slate-400 mt-1">Step-by-step state flow from multi-turn agent interaction to adaptive virtual memory restoration.</p>
        </div>
      </div>

      {/* Timeline Steps */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-8 space-y-6">
        <div className="relative">
          <div className="absolute left-8 top-0 bottom-0 w-0.5 bg-slate-800"></div>
          
          <div className="space-y-8 relative">
            {steps.map((step, idx) => {
              const Icon = step.icon;
              return (
                <div key={idx} className="flex items-start space-x-6">
                  <div className={`z-10 h-16 w-16 rounded-2xl flex items-center justify-center border shadow-lg ${
                    step.status === "completed" ? "bg-emerald-500/10 border-emerald-500/40 text-emerald-400 shadow-emerald-500/10" :
                    step.status === "active" ? "bg-indigo-500/20 border-indigo-500/60 text-indigo-300 shadow-indigo-500/20 animate-pulse" :
                    "bg-slate-950 border-slate-800 text-slate-600"
                  }`}>
                    <Icon className="h-7 w-7" />
                  </div>

                  <div className="flex-1 bg-slate-950/80 border border-slate-800 rounded-2xl p-5 space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-mono font-bold text-indigo-400">STAGE {idx + 1}</span>
                      <span className="font-mono text-xs text-slate-400 bg-slate-900 px-2.5 py-0.5 rounded-full border border-slate-800">{step.time}</span>
                    </div>
                    <h3 className="text-base font-bold text-white">{step.title}</h3>
                    <p className="text-xs text-slate-400">{step.desc}</p>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
