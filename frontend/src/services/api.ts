import axios from "axios";
import type { SystemTelemetry, ConfigProfile, Experiment, ExperimentRun, PaperDraft } from "../types";

const API_BASE = "http://127.0.0.1:8000";

export const getSystemTelemetry = async (): Promise<SystemTelemetry> => {
  const res = await axios.get(`${API_BASE}/api/memory/telemetry`);
  return res.data;
};

export const getConfigProfiles = async (): Promise<ConfigProfile[]> => {
  const res = await axios.get(`${API_BASE}/api/experiments/profiles`);
  return res.data;
};

export const createExperiment = async (data: {
  name: string;
  description?: string;
  policy: string;
  workload_type: string;
  model_name?: string;
  gpu_vram_limit_mb?: number;
  host_ram_limit_mb?: number;
}): Promise<Experiment> => {
  const res = await axios.post(`${API_BASE}/api/experiments/create`, data);
  return res.data;
};

export const runExperiment = async (expId: string): Promise<{ status: string; experiment_id: string }> => {
  const res = await axios.post(`${API_BASE}/api/experiments/${expId}/run`);
  return res.data;
};

export const listExperiments = async (): Promise<Experiment[]> => {
  const res = await axios.get(`${API_BASE}/api/experiments/list`);
  return res.data;
};

export const getExperimentDetails = async (expId: string): Promise<{ experiment: Experiment; runs: ExperimentRun[] }> => {
  const res = await axios.get(`${API_BASE}/api/experiments/${expId}`);
  return res.data;
};

export const compareAllExperiments = async (): Promise<any[]> => {
  const res = await axios.get(`${API_BASE}/api/experiments/compare/all`);
  return res.data;
};

export const generateIEEEPaper = async (expId: string): Promise<PaperDraft> => {
  const res = await axios.post(`${API_BASE}/api/paper/generate`, { experiment_id: expId });
  return res.data;
};

export const getPaperDownloadUrl = (paperId: string, format: "markdown" | "latex" | "docx"): string => {
  return `${API_BASE}/api/paper/download/${paperId}/${format}`;
};
