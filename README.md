# 🚀 VAKV: Virtual Adaptive Key-Value Cache Middleware for Long-Horizon LLM Serving

[![PyTorch](https://img.shields.io/badge/PyTorch-2.12+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.0+-61DAFB?logo=react&logoColor=black)](https://reactjs.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**VAKV** is a drop-in KV cache for Hugging Face Transformers (`transformers.Cache` subclass, `backend/app/core/vakv/`) that splits each layer's key/value cache into 64-token blocks and places them in three tiers, keeping write-once backing copies so no token is ever discarded:

- **Hot:** fp16 blocks in GPU memory.
- **Warm:** fp16 blocks in pinned host DRAM.
- **Cold:** INT4 (group-wise, g = 32) blocks in an append-only file on NVMe.

Two decode modes share the same store:

- **Lossless (VAKV-L):** gathers every block in order, just in time per layer; bit-identical to `DynamicCache`.
- **Sparse (VAKV-S):** attends to a fixed token budget (default 2,048) chosen by a utility score built on a Quest-style query-aware attention bound, plus recency, frequency and attention-sink terms.

### Measured results (RTX 3050 Laptop, 4 GB, Qwen2.5-1.5B; single runs)

| Context | Full-GPU cache | HF layer offload | VAKV-L (lossless) | VAKV-S (sparse) |
|---|---|---|---|---|
| 4K: decode ms/token | 68 | 78 | 111 | 121 |
| 16K: decode ms/token | 2,040 | 226 | 181 | 109 |
| 31K: decode ms/token | 4,402 | 1,313 | 1,014 | 103 |
| 31K: peak GPU MB | 4,502 (exceeds VRAM) | 3,648 | 3,691 | 3,427 |

VAKV-S matched the full cache on passkey and multi-key retrieval up to 16K tokens. VAKV is **slower** than the standard cache when the cache fits in memory, and prefetching did not help on a 4 GB GPU. All numbers come from `research/experiments/results/*.jsonl`; see the paper for details and limitations.

---

## ⚡ Quickstart Option 1: Docker (Recommended)

Set up and run the entire VAKV stack (Backend API + Frontend Dashboard) with a single command:

```bash
# Clone repository
git clone https://github.com/your-org/VAKV-Project.git
cd VAKV-Project

# Build and launch containers
docker-compose up --build
```

- 🌐 **Research Dashboard UI:** [http://localhost:5173/](http://localhost:5173/)
- ⚙️ **FastAPI Backend Server:** [http://127.0.0.1:8000/](http://127.0.0.1:8000/)

---

## 🛠️ Quickstart Option 2: Local Manual Setup

### Prerequisites
- **Python:** 3.10 or higher
- **Node.js:** 18.0 or higher
- **Git**

### 1. Backend Setup (PyTorch & HuggingFace Engine)

```bash
# Navigate to backend directory
cd backend

# Create and activate virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install Python dependencies
pip install -r requirements.txt

# Run backend test suite
python -m pytest tests

# Launch FastAPI Server
python run.py
```

### 2. Frontend Setup (React & Research Dashboard)

Open a new terminal window:

```bash
# Navigate to frontend directory
cd frontend

# Install Node dependencies
npm install

# Launch Vite Dev Server
npm run dev
```

The UI will automatically open at `http://localhost:5173/`.

---

## 📑 Research Paper and Experiments

- Paper: [`research/paper/VAKV_IEEE_Paper.pdf`](research/paper/VAKV_IEEE_Paper.pdf) (also `.docx`, and `.tex` + `references.bib` + `figures/` for Overleaf).
- Reproduce (GPU required, several hours on a laptop):

```bash
cd research/experiments
python run_experiments.py fidelity      # bit-exactness of lossless mode
python run_experiments.py fidelity_tf   # teacher-forced agreement of sparse modes
python run_experiments.py scaling       # memory/latency 4K-32K
python run_experiments.py accuracy      # passkey + multi-key retrieval
python run_experiments.py ablation      # attention budget
python run_experiments.py ablation_hot  # hot budget x prefetch
python make_figures.py                  # tables + figures from the JSONL logs
cd ../paper && python build_paper.py    # DOCX + PDF (needs MS Word) + LaTeX
```

---

## 📊 Research Dashboard Features (10 Interactive Pages)

1. **Dashboard:** 11 live hardware vitals (GPU Util, VRAM, TTFT, TPOT, Hit Rate) & real-time Recharts trajectory graphs.
2. **Chat:** Real-time token streaming with 6-stage runtime pipeline timeline.
3. **Memory:** Real-time page block table inspection across Hot/Warm/Cold tiers.
4. **Cache:** Hit/miss retention stats and prefetch scheduler metrics.
5. **GPU:** Hardware telemetry monitoring (`psutil`, `torch.cuda`).
6. **Experiments:** Custom workload configuration & SQLite experiment management.
7. **Benchmarks:** placement simulations of 8 workload scenarios (no model is executed; accuracy and latency are not reported here; use `research/experiments` for measured results).
8. **Comparison:** Side-by-side metric tables (Baseline vs VAKV) with LaTeX table exporter.
9. **Research Paper:** draft generator from logged dashboard experiments (author and result placeholders must be reviewed; the submitted paper is built by `research/paper/build_paper.py`).
10. **Settings:** Target model selector (`Qwen2.5`, `Llama 3.2`) & memory tier threshold configuration.

---

## 📁 Repository Structure

```
.
├── backend/
│   ├── app/
│   │   ├── api/             # FastAPI Endpoint Routers
│   │   ├── benchmarks/      # Real Hardware Stress Testing Suite
│   │   ├── core/            # HF engine; core/vakv/ = the tiered KV cache (cache.py, quant.py, runner.py)
│   │   └── utils/           # Chart Exporter & Telemetry
│   ├── tests/               # Backend PyTest Test Suite
│   └── run.py               # Uvicorn FastAPI Launcher
├── frontend/
│   ├── src/
│   │   ├── components/      # 10-Page Research Dashboard UI
│   │   ├── services/        # WebSocket & REST API Connectors
│   │   └── types/           # TypeScript Data Models
│   └── package.json
├── research/
│   ├── experiments/         # GPU experiment harness, raw JSONL logs, figure/table scripts
│   └── paper/               # IEEE paper (PDF/DOCX/TeX), builder, figures, tables, references
├── Dockerfile.backend       # Backend Docker Image Configuration
├── Dockerfile.frontend      # Frontend Docker Image Configuration
├── docker-compose.yml       # Single-Command Docker Compose Launcher
└── README.md                # Main Project Documentation
```

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
