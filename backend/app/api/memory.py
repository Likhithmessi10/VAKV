from fastapi import APIRouter
from app.core.telemetry import HardwareTelemetryCollector

router = APIRouter(prefix="/api/memory", tags=["Memory Telemetry"])

@router.get("/telemetry")
async def get_telemetry():
    return HardwareTelemetryCollector.get_system_metrics()
