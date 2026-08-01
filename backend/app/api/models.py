from fastapi import APIRouter, HTTPException
from typing import List
from app.core.model_manager import model_manager, ModelMetadata

router = APIRouter(prefix="/api/models", tags=["Model Manager"])

@router.get("", response_model=List[ModelMetadata])
async def list_models():
    """List all supported local LLMs and their download/active status."""
    return model_manager.get_all_models()

@router.get("/active", response_model=ModelMetadata)
async def get_active_model():
    """Get metadata for the currently active model."""
    return model_manager.get_active_model()

@router.post("/{model_id}/switch", response_model=ModelMetadata)
async def switch_model(model_id: str):
    """Switch active model dynamically without restarting server."""
    try:
        updated = await model_manager.switch_model(model_id)
        return updated
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.post("/{model_id}/download")
async def download_model(model_id: str):
    """Trigger background download for a HuggingFace model."""
    try:
        await model_manager.trigger_download(model_id)
        return {"status": "download_started", "model_id": model_id}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
