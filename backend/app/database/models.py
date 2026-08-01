import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, JSON, ForeignKey
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(String, primary_key=True)  # UUID or human ID
    name = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    policy = Column(String, nullable=False)  # UNPAGED, PAGED_ATTENTION, LRU_TIERED, AMVM
    workload_type = Column(String, nullable=False)  # needle_haystack, multi_turn_agent, concurrency_stress
    model_name = Column(String, default="llama-3-8b-instruct")
    status = Column(String, default="PENDING")  # PENDING, RUNNING, COMPLETED, FAILED
    config_json = Column(JSON, nullable=False)  # Memory limits, block size, policy params
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)

    runs = relationship("ExperimentRun", back_populates="experiment", cascade="all, delete-orphan")

class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id = Column(String, primary_key=True)
    experiment_id = Column(String, ForeignKey("experiments.id"), nullable=False)
    run_index = Column(Integer, nullable=False)
    
    # Core Metrics
    context_tokens = Column(Integer, default=0)
    ttft_ms = Column(Float, default=0.0)             # Time to First Token
    tpot_ms = Column(Float, default=0.0)             # Time Per Output Token
    throughput_tps = Column(Float, default=0.0)      # Tokens per second
    peak_vram_mb = Column(Float, default=0.0)        # Peak GPU memory used
    peak_ram_mb = Column(Float, default=0.0)         # Peak Host RAM used
    nvme_offload_mb = Column(Float, default=0.0)     # NVMe disk offload size
    cache_hit_rate = Column(Float, default=0.0)      # % of KV blocks served from GPU VRAM
    page_swap_count = Column(Integer, default=0)     # Total page swaps between tiers
    swap_latency_ms = Column(Float, default=0.0)     # Total page swap overhead time
    retrieval_accuracy = Column(Float, default=0.0)  # Needle-in-haystack or context fidelity score
    
    metrics_json = Column(JSON, nullable=True)
    logs_json = Column(JSON, nullable=True)
    status = Column(String, default="COMPLETED")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    experiment = relationship("Experiment", back_populates="runs")

class PaperDraft(Base):
    __tablename__ = "paper_drafts"

    id = Column(String, primary_key=True)
    title = Column(String, nullable=False)
    abstract = Column(Text, nullable=False)
    content_markdown = Column(Text, nullable=False)
    content_latex = Column(Text, nullable=False)
    experiment_ids_json = Column(JSON, nullable=False)
    figures_json = Column(JSON, nullable=True)
    tables_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
