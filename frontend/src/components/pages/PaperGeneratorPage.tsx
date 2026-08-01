import React, { useState, useEffect } from "react";
import { FileText, Download, Sparkles, RefreshCw, FileCode, FileSpreadsheet } from "lucide-react";
import type { Experiment, PaperDraft } from "../../types";

export const PaperGeneratorPage: React.FC = () => {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [selectedExp, setSelectedExp] = useState<string>("");
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [paper, setPaper] = useState<PaperDraft | null>(null);

  useEffect(() => {
    fetch("http://127.0.0.1:8000/api/experiments/list")
      .then((res) => res.json())
      .then((data) => {
        setExperiments(data);
        if (data.length > 0) setSelectedExp(data[0].id);
      })
      .catch(console.error);
  }, []);

  const handleGenerate = async () => {
    if (!selectedExp) return;
    setIsGenerating(true);
    try {
      const res = await fetch("http://127.0.0.1:8000/api/paper/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ experiment_id: selectedExp })
      });
      if (res.ok) {
        const data = await res.json();
        setPaper(data);
      }
    } catch (e) {
      console.error("Error generating paper draft", e);
    } finally {
      setIsGenerating(false);
    }
  };

  const handleDownload = (fmt: string) => {
    if (!paper) return;
    window.open(`http://127.0.0.1:8000/api/paper/download/${paper.paper_id}/${fmt}`, "_blank");
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between bg-slate-900/80 p-5 rounded-2xl border border-slate-800 backdrop-blur-md">
        <div>
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <FileText className="h-6 w-6 text-indigo-400" />
            Automated IEEE Paper Generator & Exporter
          </h2>
          <p className="text-xs text-slate-400 mt-1">Generates publication-ready IEEE paper drafts strictly from database runs (0% fabricated data).</p>
        </div>
      </div>

      {/* Experiment Selector & Action Bar */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 flex flex-col sm:flex-row items-center justify-between gap-4">
        <div className="flex items-center space-x-3 w-full sm:w-auto">
          <label className="text-xs text-slate-400 font-medium">Select Empirical Trial:</label>
          <select
            value={selectedExp}
            onChange={(e) => setSelectedExp(e.target.value)}
            className="bg-slate-950 border border-slate-800 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-indigo-500"
          >
            {experiments.map((e) => (
              <option key={e.id} value={e.id}>{e.name} ({e.id})</option>
            ))}
          </select>
        </div>

        <button
          disabled={isGenerating || !selectedExp}
          onClick={handleGenerate}
          className="w-full sm:w-auto px-6 py-2.5 rounded-xl bg-gradient-to-r from-indigo-600 via-blue-600 to-cyan-600 text-white font-bold text-xs flex items-center justify-center gap-2 hover:opacity-90 disabled:opacity-50 transition shadow-lg shadow-indigo-500/20"
        >
          {isGenerating ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
          {isGenerating ? "Compiling IEEE Draft..." : "Generate IEEE Paper Draft"}
        </button>
      </div>

      {/* Paper Content Preview & Downloads */}
      {paper && (
        <div className="space-y-6">
          {/* Download Buttons */}
          <div className="flex flex-wrap items-center gap-2 bg-slate-900/60 p-4 rounded-2xl border border-slate-800">
            <span className="text-xs text-slate-400 font-semibold mr-2">Export Paper Formats:</span>
            <button onClick={() => handleDownload("markdown")} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-mono flex items-center gap-1.5 border border-slate-700">
              <FileText className="h-3.5 w-3.5 text-blue-400" /> Markdown (.md)
            </button>
            <button onClick={() => handleDownload("latex")} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-mono flex items-center gap-1.5 border border-slate-700">
              <FileCode className="h-3.5 w-3.5 text-emerald-400" /> IEEE LaTeX (.tex)
            </button>
            <button onClick={() => handleDownload("docx")} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-mono flex items-center gap-1.5 border border-slate-700">
              <Download className="h-3.5 w-3.5 text-indigo-400" /> Word (.docx)
            </button>
            <button onClick={() => handleDownload("pdf")} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-mono flex items-center gap-1.5 border border-slate-700">
              <Download className="h-3.5 w-3.5 text-rose-400" /> PDF Layout (.pdf)
            </button>
            <button onClick={() => handleDownload("csv")} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-mono flex items-center gap-1.5 border border-slate-700">
              <FileSpreadsheet className="h-3.5 w-3.5 text-cyan-400" /> Dataset (.csv)
            </button>
            <button onClick={() => handleDownload("bibtex")} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-mono flex items-center gap-1.5 border border-slate-700">
              <FileCode className="h-3.5 w-3.5 text-purple-400" /> BibTeX (.bib)
            </button>
          </div>

          {/* Paper Markdown Rendering Box */}
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-6 font-mono text-xs text-slate-200 leading-relaxed whitespace-pre-wrap max-h-[600px] overflow-y-auto">
            {paper.content_markdown}
          </div>
        </div>
      )}
    </div>
  );
};
