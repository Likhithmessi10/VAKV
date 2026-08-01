# VAKV Developer Guide & Architecture Specification

This guide details the internal module architecture, backend services, and frontend component layout of the VAKV platform.

## Backend Architecture Overview

The backend is built with FastAPI and SQLite (Async SQLAlchemy), structured into modular layers:

```
backend/
├── app/
│   ├── api/             # FastAPI Endpoint Routers
│   │   ├── inference.py # Streaming Inference & Playground endpoints
│   │   ├── memory.py    # Telemetry and Memory stats endpoints
│   │   ├── models.py    # Local Model Manager endpoints
│   │   ├── experiments.py # Trial setup and comparison runner
│   │   └── paper.py     # IEEE paper compilation and exporter
│   ├── core/            # Core Engine Logic
│   │   ├── model_manager.py  # Model downloader, VRAM estimator, registry
│   │   ├── memory_manager.py # AMVM Virtual Memory Paging Engine
│   │   ├── llm_engine.py     # Mode A vs Mode B Inference Engine
│   │   └── paper_generator.py # IEEE Draft Generator
│   ├── benchmarks/      # Benchmark Suite
│   │   ├── needle_haystack.py
│   │   ├── longbench.py
│   │   ├── ruler.py
│   │   ├── synthetic_long_conv.py
│   │   └── agentbench.py
│   ├── database/        # Async SQLAlchemy Models & DB Init
│   └── utils/           # Chart Exporter (PNG, SVG, CSV)
```

## Adding New Benchmark Workloads

To add a custom benchmark workload:
1. Create a new runner class in `backend/app/benchmarks/my_benchmark.py`.
2. Implement the static `run(policy, context_sizes, gpu_vram_mb)` method returning list of metric dicts.
3. Register the benchmark in `backend/app/api/experiments.py` under `_run_benchmark_helper`.
