# VAKV Installation & Hardware Setup Guide

This guide provides step-by-step setup instructions for deploying the VAKV platform on Linux, Windows, CUDA GPU, or CPU environments.

## Prerequisites
- **Python:** 3.10 or higher
- **Node.js:** v18.0+ & npm
- **GPU Hardware (Optional):** NVIDIA RTX 3090 / 4090 / A100 / H100 with CUDA 12+
- **CPU Hardware:** 16+ GB DRAM for CPU/RAM offloading testing

---

## 1. Backend Setup

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows)
venv\Scripts\activate
# Activate virtual environment (Linux/macOS)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run pytest verification
python -m pytest tests

# Start FastAPI server
python run.py
```

*The API server will listen at `http://127.0.0.1:8000`.*

---

## 2. Frontend Setup

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Build production bundle
npm run build

# Start development server
npm run dev
```

*Open `http://localhost:5173` in your browser.*

---

## 3. Docker Deployment

```bash
# Build and launch isolated containers
docker-compose up --build
```
