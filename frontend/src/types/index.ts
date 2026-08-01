export interface MemoryStats {
  policy: string;
  total_blocks_allocated: number;
  gpu_blocks_used: number;
  gpu_blocks_max: number;
  host_blocks_used: number;
  host_blocks_max: number;
  nvme_blocks_used: number;
  nvme_blocks_max: number;
  gpu_vram_used_mb: number;
  gpu_vram_max_mb: number;
  host_ram_used_mb: number;
  nvme_disk_used_mb: number;
  cache_hit_count: number;
  cache_miss_count: number;
  hit_rate: number;
  page_swaps: number;
  swap_latency_ms: number;
  fragmentation_ratio: number;
}

export interface ModelMetadata {
  id: string;
  name: string;
  hf_repo: string;
  param_count_b: number;
  context_length: number;
  default_quantization: string;
  vram_fp16_mb: number;
  vram_quant_mb: number;
  download_status: 'not_downloaded' | 'downloading' | 'downloaded' | 'active';
  download_progress: number;
  downloaded_size_mb: number;
  total_size_mb: number;
  is_active: boolean;
  supported_quantizations: string[];
}

export interface SystemTelemetry {
  timestamp: number;
  cpu_percent: number;
  cpu_count: number;
  ram_total_gb: number;
  ram_used_gb: number;
  ram_percent: number;
  disk_total_gb: number;
  disk_used_gb: number;
  disk_percent: number;
  gpu: {
    available: boolean;
    name: string;
    vram_total_mb: number;
    vram_used_mb: number;
    vram_reserved_mb?: number;
    utilization_percent: number;
  };
}

export interface ConfigProfile {
  id: string;
  name: string;
  policy: string;
  description: string;
  gpu_vram_limit_mb: number;
  host_ram_limit_mb: number;
}

export interface Experiment {
  id: string;
  name: string;
  description: string;
  policy: string;
  workload_type: string;
  model_name: string;
  status: string;
  created_at: string;
  completed_at?: string;
  config_json: Record<string, any>;
}

export interface ExperimentRun {
  id: string;
  experiment_id: string;
  run_index: number;
  context_tokens: number;
  ttft_ms: number;
  tpot_ms: number;
  throughput_tps: number;
  peak_vram_mb: number;
  peak_ram_mb: number;
  nvme_offload_mb: number;
  cache_hit_rate: number;
  page_swap_count: number;
  swap_latency_ms: number;
  retrieval_accuracy: number;
  status: string;
  metrics_json?: Record<string, any>;
}

export interface PaperDraft {
  paper_id: string;
  title: string;
  abstract: string;
  content_markdown: string;
  content_latex?: string;
  figures: Record<string, any>;
  docx_path?: string;
  latex_path?: string;
  pdf_path?: string;
  csv_path?: string;
}

export interface StressMetric {
  gpu_usage_percent: number;
  cpu_usage_percent: number;
  peak_vram_mb: number;
  ttft_ms: number;
  tpot_ms: number;
  throughput_tps: number;
  cache_hit_rate: number;
  page_swaps: number;
  context_restorations: number;
  oom_events: number;
  accuracy_percent: number;
  latency_ms: number;
  status: string;
  context_tokens: number;
  host_ram_used_mb: number;
  nvme_disk_used_mb: number;
}

export interface StressScenarioResult {
  scenario_id: string;
  scenario_name: string;
  baseline: StressMetric;
  vakv: StressMetric;
  improvements: {
    vram_reduction_percent: number;
    ttft_speedup_factor: string;
    throughput_gain_percent: string;
    hit_rate_gain: string;
    oom_prevented: number;
  };
}

export type PageTab = 
  | 'dashboard'
  | 'chat'
  | 'memory'
  | 'cache'
  | 'gpu'
  | 'experiments'
  | 'benchmarks'
  | 'comparison'
  | 'paper'
  | 'settings'
  | 'models';

