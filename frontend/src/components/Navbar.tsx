import React from "react";
import { 
  Activity, MessageSquare, Cpu, Layers, Database, 
  Grid, Zap, BarChart3, FileText, Settings, ShieldCheck 
} from "lucide-react";
import type { PageTab } from "../types";

interface NavbarProps {
  activeTab: PageTab;
  setActiveTab: (tab: PageTab) => void;
}

export const Navbar: React.FC<NavbarProps> = ({ activeTab, setActiveTab }) => {
  const navItems: { id: PageTab; label: string; icon: any }[] = [
    { id: "dashboard", label: "Dashboard", icon: Activity },
    { id: "chat", label: "Chat", icon: MessageSquare },
    { id: "memory", label: "Memory", icon: Database },
    { id: "cache", label: "Cache", icon: Grid },
    { id: "gpu", label: "GPU", icon: Zap },
    { id: "experiments", label: "Experiments", icon: Layers },
    { id: "benchmarks", label: "Benchmarks", icon: BarChart3 },
    { id: "comparison", label: "Comparison", icon: ShieldCheck },
    { id: "paper", label: "Research Paper", icon: FileText },
    { id: "settings", label: "Settings", icon: Settings },
  ];

  return (
    <header className="bg-slate-900/95 backdrop-blur-md border-b border-slate-800 sticky top-0 z-50 px-4 py-2.5">
      <div className="max-w-7xl mx-auto flex items-center justify-between gap-4">
        {/* Brand Header */}
        <div className="flex items-center space-x-3 cursor-pointer shrink-0" onClick={() => setActiveTab("dashboard")}>
          <div className="h-9 w-9 rounded-xl bg-gradient-to-tr from-indigo-600 via-blue-500 to-cyan-500 flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <Cpu className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="font-bold text-base text-white tracking-tight">VAKV Research Platform</h1>
              <span className="bg-cyan-500/10 text-cyan-400 border border-cyan-500/20 text-[10px] px-2 py-0.5 rounded-full font-mono flex items-center gap-1">
                <ShieldCheck className="h-3 w-3" /> IEEE 2.0
              </span>
            </div>
            <p className="text-[11px] text-slate-400">Adaptive Memory Virtualization Middleware for LLMs</p>
          </div>
        </div>

        {/* Navigation Items */}
        <nav className="flex items-center space-x-1 bg-slate-950/80 p-1 rounded-xl border border-slate-800 overflow-x-auto">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold whitespace-nowrap transition-all duration-200 ${
                  isActive
                    ? "bg-gradient-to-r from-indigo-600 to-cyan-600 text-white shadow-sm shadow-indigo-500/20"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/60"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Live Engine Status Indicator */}
        <div className="hidden lg:flex items-center space-x-2 shrink-0">
          <span className="relative flex h-2.5 w-2.5">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
            <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-emerald-500"></span>
          </span>
          <span className="text-[11px] font-mono text-slate-300">VAKV Engine Ready</span>
        </div>
      </div>
    </header>
  );
};
