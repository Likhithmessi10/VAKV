import uuid
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from app.core.memory_manager import VirtualMemoryManager
from app.core.llm_engine import LLMAgentEngine
from app.core.model_manager import model_manager

router = APIRouter(prefix="/api/inference", tags=["Inference Playground"])

memory_managers = {}

class InferenceRequest(BaseModel):
    session_id: str = ""
    policy: str = "AMVM"
    execution_mode: str = "VAKV"  # "BASELINE" (Mode A) or "VAKV" (Mode B)
    model_id: str = "llama-3.2-3b"
    prompt: str
    gpu_vram_limit_mb: float = 8192.0
    max_tokens: int = 64

@router.post("/run")
async def run_single_inference(req: InferenceRequest):
    session_id = req.session_id or f"session_{uuid.uuid4().hex[:8]}"
    mode = req.execution_mode.upper()
    policy = "UNPAGED" if mode in ["BASELINE", "MODE_A"] else "AMVM"

    key = f"{policy}_{mode}_{req.gpu_vram_limit_mb}"
    if key not in memory_managers:
        memory_managers[key] = VirtualMemoryManager(policy=policy, gpu_vram_limit_mb=req.gpu_vram_limit_mb)
    
    mm = memory_managers[key]
    engine = LLMAgentEngine(memory_manager=mm)
    
    # Check model selection
    active_m = model_manager.get_model(req.model_id)
    if active_m:
        engine.set_active_model(active_m.name)

    events = []
    async for event in engine.stream_inference(
        session_id=session_id,
        prompt=req.prompt,
        max_new_tokens=req.max_tokens,
        execution_mode=req.execution_mode
    ):
        events.append(event)
    
    return {"status": "SUCCESS", "execution_mode": mode, "events": events}

@router.websocket("/ws")
async def websocket_inference(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            exec_mode = data.get("execution_mode", "VAKV").upper()
            policy = "UNPAGED" if exec_mode in ["BASELINE", "MODE_A"] else "AMVM"
            prompt = data.get("prompt", "Analyze adaptive memory tiering.")
            session_id = data.get("session_id", f"ws_{uuid.uuid4().hex[:6]}")
            vram = data.get("gpu_vram_limit_mb", 8192.0)
            max_tokens = data.get("max_tokens", 64)
            model_id = data.get("model_id", "llama-3.2-3b")

            mm = VirtualMemoryManager(policy=policy, gpu_vram_limit_mb=vram)
            engine = LLMAgentEngine(memory_manager=mm)
            
            active_m = model_manager.get_model(model_id)
            if active_m:
                engine.set_active_model(active_m.name)

            async for event in engine.stream_inference(
                session_id=session_id,
                prompt=prompt,
                max_new_tokens=max_tokens,
                execution_mode=exec_mode
            ):
                await websocket.send_json(event)

    except WebSocketDisconnect:
        pass
