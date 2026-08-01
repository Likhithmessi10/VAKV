import React, { useState, useEffect } from "react";
import { FileText, Download, Sparkles, CheckCircle2, Code, FileCode } from "lucide-react";
import { listExperiments, generateIEEEPaper, getPaperDownloadUrl } from "../services/api";
import type { Experiment, PaperDraft } from "../types";

export const IEEEPaperGenerator: React.FC = () => {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [selectedExpId, setSelectedExpId] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [paper, setPaper] = useState<PaperDraft | null>(null);
  const [viewMode, setViewMode] = useState<"markdown" | "latex">("markdown");

  useEffect(() => {
    fetchCompletedExperiments();
  }, []);

  const fetchCompletedExperiments = async () => {
    try {
      const data = await listExperiments();
      const completed = data.filter((e) => e.status === "COMPLETED");
      setExperiments(completed);
      if (completed.length > 0) {
        setSelectedExpId(completed[0].id);
      }
    } catch (err) {
      console.error(err);
    }
  };

  const handleGenerate = async () => {
    if (!selectedExpId) return;
    setIsGenerating(true);
    try {
      const res = await generateIEEEPaper(selectedExpId);
      setPaper(res);
    } catch (err) {
      console.error(err);
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h2 className="text-lg font-bold text-white flex items-center gap-2">
              <FileText className="h-5 w-5 text-indigo-400" /> IEEE Research Paper Generator Module
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Automatically compiles a complete, publication-ready IEEE conference paper draft derived strictly from empirical database runs.
            </p>
          </div>

          <span className="bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 text-xs px-3 py-1 rounded-full font-mono flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5" /> No Fabricated Results Guaranteed
          </span>
        </div>

        <div className="flex items-center space-x-4 bg-slate-950 p-4 rounded-xl border border-slate-800">
          <div className="flex-1">
            <label className="block text-xs text-slate-400 mb-1 font-medium">Select Empirical Experiment Run:</label>
            <select
              value={selectedExpId}
              onChange={(e) => setSelectedExpId(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700 text-white text-xs rounded-xl p-2.5 font-semibold focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              {experiments.length > 0 ? (
                experiments.map((exp) => (
                  <option key={exp.id} value={exp.id}>
                    {exp.name} ({exp.policy} - {exp.workload_type})
                  </option>
                ))
              ) : (
                <option value="">No completed experiments found. Run a benchmark first!</option>
              )}
            </select>
          </div>

          <button
            onClick={handleGenerate}
            disabled={isGenerating || !selectedExpId}
            className="mt-5 bg-gradient-to-r from-indigo-600 to-blue-600 hover:from-indigo-500 hover:to-blue-500 disabled:opacity-50 text-white font-semibold py-2.5 px-6 rounded-xl text-xs flex items-center space-x-2 shadow-lg shadow-indigo-500/20 transition-all"
          >
            {isGenerating ? (
              <>
                <div className="h-4 w-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                <span>Compiling IEEE Draft...</span>
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4 fill-white" />
                <span>Compile IEEE Paper Draft</span>
              </>
            )}
          </button>
        </div>
      </div>

      {paper && (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl">
          <div className="flex items-center justify-between mb-6 pb-4 border-b border-slate-800">
            <div className="flex items-center space-x-2">
              <button
                onClick={() => setViewMode("markdown")}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center space-x-1.5 transition ${
                  viewMode === "markdown" ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-400 hover:text-white"
                }`}
              >
                <FileText className="h-3.5 w-3.5" />
                <span>Formatted Markdown</span>
              </button>

              <button
                onClick={() => setViewMode("latex")}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center space-x-1.5 transition ${
                  viewMode === "latex" ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-400 hover:text-white"
                }`}
              >
                <Code className="h-3.5 w-3.5" />
                <span>IEEE LaTeX (.tex) Source</span>
              </button>
            </div>

            <div className="flex items-center space-x-2">
              <a
                href={getPaperDownloadUrl(paper.paper_id, "markdown")}
                download
                className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg flex items-center space-x-1.5 border border-slate-700 transition"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Download .MD</span>
              </a>

              <a
                href={getPaperDownloadUrl(paper.paper_id, "latex")}
                download
                className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg flex items-center space-x-1.5 border border-slate-700 transition"
              >
                <FileCode className="h-3.5 w-3.5" />
                <span>Download .TEX</span>
              </a>

              <a
                href={getPaperDownloadUrl(paper.paper_id, "docx")}
                download
                className="px-3 py-1.5 bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold rounded-lg flex items-center space-x-1.5 shadow-md transition"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Download IEEE .DOCX</span>
              </a>
            </div>
          </div>

          <div className="bg-slate-950 rounded-xl border border-slate-800 p-6 font-mono text-xs text-slate-200 leading-relaxed max-h-[600px] overflow-y-auto whitespace-pre-wrap">
            {viewMode === "markdown" ? paper.content_markdown : paper.content_latex}
          </div>
        </div>
      )}
    </div>
  );
};
