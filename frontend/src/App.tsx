import { useState } from "react";
import { Navbar } from "./components/Navbar";
import { DashboardPage } from "./components/pages/DashboardPage";
import { ChatPage } from "./components/pages/ChatPage";
import { ModelManagerPage } from "./components/pages/ModelManagerPage";
import { ExperimentsPage } from "./components/pages/ExperimentsPage";
import { MemoryVisualizationPage } from "./components/pages/MemoryVisualizationPage";
import { CacheVisualizationPage } from "./components/pages/CacheVisualizationPage";
import { GpuTelemetryPage } from "./components/pages/GpuTelemetryPage";
import { BenchmarksPage } from "./components/pages/BenchmarksPage";
import { ComparisonPage } from "./components/pages/ComparisonPage";
import { PaperGeneratorPage } from "./components/pages/PaperGeneratorPage";
import { SettingsPage } from "./components/pages/SettingsPage";
import type { PageTab } from "./types";

export function App() {
  const [activeTab, setActiveTab] = useState<PageTab>("dashboard");

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <Navbar activeTab={activeTab} setActiveTab={setActiveTab} />

      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 space-y-6">
        {activeTab === "dashboard" && <DashboardPage />}
        {activeTab === "chat" && <ChatPage />}
        {activeTab === "memory" && <MemoryVisualizationPage />}
        {activeTab === "cache" && <CacheVisualizationPage />}
        {activeTab === "gpu" && <GpuTelemetryPage />}
        {activeTab === "experiments" && <ExperimentsPage />}
        {activeTab === "benchmarks" && <BenchmarksPage />}
        {activeTab === "comparison" && <ComparisonPage />}
        {activeTab === "paper" && <PaperGeneratorPage />}
        {activeTab === "settings" && <SettingsPage />}
        {activeTab === "models" && <ModelManagerPage />}
      </main>

      <footer className="bg-slate-900 border-t border-slate-800 py-3 px-6 text-center text-xs text-slate-500">
        <p>VAKV AI Systems Research Platform: Adaptive Memory Virtualization Middleware for Long-Horizon LLM Agent Systems • IEEE Publication Ready</p>
      </footer>
    </div>
  );
}

export default App;
