import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.database.db import init_db
from app.api.inference import router as inference_router
from app.api.memory import router as memory_router
from app.api.experiments import router as experiments_router
from app.api.paper import router as paper_router
from app.api.models import router as models_router

app = FastAPI(
    title="VAKV Research Platform",
    description="Adaptive Memory Virtualization Middleware for Long-Horizon LLM Agent Systems",
    version="2.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(inference_router)
app.include_router(memory_router)
app.include_router(experiments_router)
app.include_router(paper_router)
app.include_router(models_router)

# Serve static exports (IEEE figures and generated DOCX/PDF files)
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static_exports")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.on_event("startup")
async def on_startup():
    await init_db()

@app.get("/")
async def root():
    return {
        "platform": "Adaptive Memory Virtualization Middleware (VAKV)",
        "version": "2.0.0",
        "status": "ONLINE",
        "docs_url": "/docs"
    }
