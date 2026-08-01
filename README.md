# 🚀 VAKV: Virtual Adaptive Key-Value Cache Middleware for Long-Horizon LLM Serving

[![PyTorch](https://img.shields.io/badge/PyTorch-2.12+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.0+-61DAFB?logo=react&logoColor=black)](https://reactjs.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**VAKV (Virtual Adaptive Key-Value Memory)** is a physical PyTorch middleware framework that virtualizes and manages the exact `past_key_values` tensors returned by HuggingFace Transformer models (`AutoModelForCausalLM.forward()`).

By evaluating real attention utility scores $S_{\text{attn}}(B_i) = \text{mean}(\text{softmax}(Q \cdot K_i^T / \sqrt{d_{\text{head}}}))$, VAKV dynamically pages KV cache blocks across **3 Memory Tiers**:
- 🔥 **Hot Tier (Primary Device Memory / VRAM):** High-utility Float16 tensors.
- 🟡 **Warm Tier (Host CPU DRAM):** Intermediate recency blocks offloaded via `tensor.to('cpu')`.
- ❄️ **Cold Tier (NVMe Disk Storage):** 4-bit INT4 quantized serialized tensors via `torch.save()`.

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

# Run backend test suite (6/6 tests passing)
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

## 📑 Easy Project Explanation

For a simplified, easy-to-understand breakdown of the problem, solution, accuracy results, and tools used, read our guide:
📖 **[View Simple Explanation Guide (`paper/EXPLANATION.md`)](paper/EXPLANATION.md)**

---

## 📊 Research Dashboard Features (10 Interactive Pages)

1. **Dashboard:** 11 live hardware vitals (GPU Util, VRAM, TTFT, TPOT, Hit Rate) & real-time Recharts trajectory graphs.
2. **Chat:** Real-time token streaming with 6-stage runtime pipeline timeline.
3. **Memory:** Real-time page block table inspection across Hot/Warm/Cold tiers.
4. **Cache:** Hit/miss retention stats and prefetch scheduler metrics.
5. **GPU:** Hardware telemetry monitoring (`psutil`, `torch.cuda`).
6. **Experiments:** Custom workload configuration & SQLite experiment management.
7. **Benchmarks:** 8 real hardware stress scenarios (Needle in Haystack, 1K-Turn Conv, Multi-Agent).
8. **Comparison:** Side-by-side metric tables (Baseline vs VAKV) with LaTeX table exporter.
9. **Research Paper:** One-click automated IEEE paper package generator (LaTeX, Markdown, DOCX, BibTeX).
10. **Settings:** Target model selector (`Qwen2.5`, `Llama 3.2`) & memory tier threshold configuration.

---

## 📝 Generating IEEE Research Paper Package

To programmatically generate a complete 5-page IEEE Conference Paper package:

```bash
# Run pytest verification
cd backend
python -m pytest tests

# Generate IEEE Draft package via API endpoint
curl -X POST http://127.0.0.1:8000/api/paper/generate?exp_id=exp_demo_1
```

Generated outputs will be saved in `paper/IEEE/`:
- `ieee_paper.tex` (Standard IEEEtran double-column LaTeX format)
- `ieee_paper.md` (Compiled Markdown format)
- `ieee_paper.docx` (MS Word document)
- `paper_assets/figures/` (High-resolution 300 DPI Matplotlib charts)

---

## 📁 Repository Structure

```
.
├── backend/
│   ├── app/
│   │   ├── api/             # FastAPI Endpoint Routers
│   │   ├── benchmarks/      # Real Hardware Stress Testing Suite
│   │   ├── core/            # PyTorch Memory Manager & HuggingFace Engine
│   │   └── utils/           # Chart Exporter & Telemetry
│   ├── tests/               # Backend PyTest Test Suite
│   └── run.py               # Uvicorn FastAPI Launcher
├── frontend/
│   ├── src/
│   │   ├── components/      # 10-Page Research Dashboard UI
│   │   ├── services/        # WebSocket & REST API Connectors
│   │   └── types/           # TypeScript Data Models
│   └── package.json
├── paper/
│   ├── EXPLANATION.md       # Simple Easy-to-Understand Project Guide
│   └── IEEE/                # Generated IEEE Research Paper Package
├── paper_assets/            # High-Resolution Figures, Tables & Equations
├── Dockerfile.backend       # Backend Docker Image Configuration
├── Dockerfile.frontend      # Frontend Docker Image Configuration
├── docker-compose.yml       # Single-Command Docker Compose Launcher
└── README.md                # Main Project Documentation
```

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
