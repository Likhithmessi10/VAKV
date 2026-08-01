# VAKV REST & WebSocket API Documentation

This document describes all REST endpoints and WebSocket protocols exposed by the VAKV FastAPI backend server.

---

## 1. Model Manager API (`/api/models`)

### `GET /api/models`
- **Description:** Returns metadata for all supported local LLMs.
- **Response:** List of `ModelMetadata` objects.

### `GET /api/models/active`
- **Description:** Returns metadata for the currently active model.

### `POST /api/models/{model_id}/switch`
- **Description:** Dynamic model hot-swapping without server restart.

### `POST /api/models/{model_id}/download`
- **Description:** Asynchronous HuggingFace model download trigger.

---

## 2. Inference Playground API (`/api/inference`)

### `POST /api/inference/run`
- **Body Parameters:**
  - `execution_mode`: `"BASELINE"` (Mode A) or `"VAKV"` (Mode B)
  - `model_id`: Target model identifier
  - `prompt`: Text string
  - `gpu_vram_limit_mb`: Memory limit
- **Response:** Array of streaming token events and telemetry.

---

## 3. Experiment Manager API (`/api/experiments`)

### `POST /api/experiments/create`
- **Description:** Registers a controlled experiment configuration.

### `POST /api/experiments/run_comparison`
- **Description:** Automatically executes Mode A (Baseline) and Mode B (VAKV) side-by-side.

---

## 4. IEEE Paper Generator API (`/api/paper`)

### `POST /api/paper/generate`
- **Description:** Compiles IEEE paper draft based strictly on empirical runs.

### `GET /api/paper/download/{paper_id}/{fmt}`
- **Formats Supported:** `markdown`, `latex`, `docx`, `pdf`, `csv`, `bibtex`.
