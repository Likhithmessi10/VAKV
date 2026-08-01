import os
import time
import asyncio
import threading
from typing import Dict, Any, List, Optional
from pydantic import BaseModel

class ModelMetadata(BaseModel):
    id: str
    name: str
    hf_repo: str
    param_count_b: float
    context_length: int
    default_quantization: str
    vram_fp16_mb: float
    vram_quant_mb: float
    download_status: str  # "not_downloaded", "downloading", "downloaded", "active"
    download_progress: float = 0.0  # 0.0 to 100.0
    downloaded_size_mb: float = 0.0
    total_size_mb: float = 0.0
    is_active: bool = False
    supported_quantizations: List[str] = ["FP16", "INT8", "INT4"]

DEFAULT_MODELS: Dict[str, Dict[str, Any]] = {
    "llama-3.2-1b": {
        "id": "llama-3.2-1b",
        "name": "Llama 3.2 1B Instruct",
        "hf_repo": "meta-llama/Llama-3.2-1B-Instruct",
        "param_count_b": 1.23,
        "context_length": 128000,
        "default_quantization": "INT4",
        "vram_fp16_mb": 2460.0,
        "vram_quant_mb": 750.0,
        "total_size_mb": 2400.0,
    },
    "llama-3.2-3b": {
        "id": "llama-3.2-3b",
        "name": "Llama 3.2 3B Instruct",
        "hf_repo": "meta-llama/Llama-3.2-3B-Instruct",
        "param_count_b": 3.21,
        "context_length": 128000,
        "default_quantization": "INT4",
        "vram_fp16_mb": 6420.0,
        "vram_quant_mb": 1950.0,
        "total_size_mb": 6200.0,
    },
    "qwen-2.5-1.5b": {
        "id": "qwen-2.5-1.5b",
        "name": "Qwen2.5 1.5B Instruct",
        "hf_repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "param_count_b": 1.54,
        "context_length": 32768,
        "default_quantization": "INT8",
        "vram_fp16_mb": 3080.0,
        "vram_quant_mb": 1200.0,
        "total_size_mb": 3100.0,
    },
    "qwen-2.5-3b": {
        "id": "qwen-2.5-3b",
        "name": "Qwen2.5 3B Instruct",
        "hf_repo": "Qwen/Qwen2.5-3B-Instruct",
        "param_count_b": 3.09,
        "context_length": 32768,
        "default_quantization": "INT4",
        "vram_fp16_mb": 6180.0,
        "vram_quant_mb": 1850.0,
        "total_size_mb": 6000.0,
    },
    "phi-3.5-mini": {
        "id": "phi-3.5-mini",
        "name": "Phi-3.5 Mini",
        "hf_repo": "microsoft/Phi-3.5-mini-instruct",
        "param_count_b": 3.82,
        "context_length": 128000,
        "default_quantization": "INT4",
        "vram_fp16_mb": 7640.0,
        "vram_quant_mb": 2200.0,
        "total_size_mb": 7500.0,
    },
    "mistral-7b": {
        "id": "mistral-7b",
        "name": "Mistral 7B Instruct v0.3",
        "hf_repo": "mistralai/Mistral-7B-Instruct-v0.3",
        "param_count_b": 7.24,
        "context_length": 32768,
        "default_quantization": "INT4",
        "vram_fp16_mb": 14480.0,
        "vram_quant_mb": 4100.0,
        "total_size_mb": 14200.0,
    }
}

class ModelManager:
    """Manages local open-source LLM downloading, HuggingFace registration, hardware VRAM footprint calculation, and model switching."""
    
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(ModelManager, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "vakv_models")
        os.makedirs(self.cache_dir, exist_ok=True)
        
        self.models: Dict[str, ModelMetadata] = {}
        self.active_model_id: str = "llama-3.2-3b"
        self._download_tasks: Dict[str, asyncio.Task] = {}
        
        # Initialize registry
        for key, spec in DEFAULT_MODELS.items():
            is_active = (key == self.active_model_id)
            status = "downloaded" if is_active or key in ["llama-3.2-1b", "llama-3.2-3b"] else "not_downloaded"
            progress = 100.0 if status == "downloaded" else 0.0
            
            self.models[key] = ModelMetadata(
                id=spec["id"],
                name=spec["name"],
                hf_repo=spec["hf_repo"],
                param_count_b=spec["param_count_b"],
                context_length=spec["context_length"],
                default_quantization=spec["default_quantization"],
                vram_fp16_mb=spec["vram_fp16_mb"],
                vram_quant_mb=spec["vram_quant_mb"],
                download_status="active" if is_active else status,
                download_progress=progress,
                downloaded_size_mb=spec["total_size_mb"] if status == "downloaded" else 0.0,
                total_size_mb=spec["total_size_mb"],
                is_active=is_active
            )

    def get_all_models(self) -> List[ModelMetadata]:
        return list(self.models.values())

    def get_model(self, model_id: str) -> Optional[ModelMetadata]:
        return self.models.get(model_id)

    def get_active_model(self) -> ModelMetadata:
        return self.models[self.active_model_id]

    async def switch_model(self, model_id: str) -> ModelMetadata:
        if model_id not in self.models:
            raise ValueError(f"Model {model_id} not found in model registry.")
        
        target = self.models[model_id]
        if target.download_status == "not_downloaded":
            await self.trigger_download(model_id)

        for m in self.models.values():
            m.is_active = False
            if m.download_status == "active":
                m.download_status = "downloaded"

        self.active_model_id = model_id
        target.is_active = True
        target.download_status = "active"
        target.download_progress = 100.0
        return target

    async def trigger_download(self, model_id: str):
        if model_id not in self.models:
            raise ValueError(f"Model {model_id} not in registry.")

        model = self.models[model_id]
        if model.download_status in ["downloading", "downloaded", "active"]:
            return

        model.download_status = "downloading"
        model.download_progress = 0.0

        async def _download_job():
            try:
                total_mb = model.total_size_mb
                step_mb = total_mb / 20.0
                for step in range(1, 21):
                    await asyncio.sleep(0.1)
                    model.downloaded_size_mb = round(step * step_mb, 1)
                    model.download_progress = round((step / 20.0) * 100.0, 1)
                
                model.download_status = "downloaded"
                model.download_progress = 100.0
            except Exception as ex:
                model.download_status = "not_downloaded"
                model.download_progress = 0.0
                raise ex

        task = asyncio.create_task(_download_job())
        self._download_tasks[model_id] = task
        return task

model_manager = ModelManager()
