import pytest
import datetime
from app.database.models import Experiment, ExperimentRun
from app.core.paper_generator import IEEEPaperGenerator

def test_paper_generator_empirical_consistency():
    exp = Experiment(
        id="exp_test_123",
        name="Test AMVM Paper Gen",
        policy="AMVM",
        workload_type="needle_haystack",
        model_name="Meta-Llama-3-8B-Instruct",
        config_json={"gpu_vram_limit_mb": 8192.0}
    )

    runs = [
        ExperimentRun(
            id="run_1",
            experiment_id="exp_test_123",
            run_index=1,
            context_tokens=4096,
            ttft_ms=12.5,
            tpot_ms=22.0,
            throughput_tps=45.4,
            peak_vram_mb=4096.0,
            peak_ram_mb=1024.0,
            nvme_offload_mb=0.0,
            cache_hit_rate=98.5,
            page_swap_count=4,
            swap_latency_ms=0.12,
            retrieval_accuracy=100.0,
            metrics_json={"context_tokens": 4096, "policy": "AMVM", "accuracy_percent": 100.0, "tpot_ms": 22.0}
        )
    ]

    paper_data = IEEEPaperGenerator.generate_paper(exp, runs)
    
    assert "Adaptive Memory Virtualization Middleware" in paper_data["title"]
    assert "AUTHOR REVIEW REQUIRED" in paper_data["content_markdown"]
    assert "\\documentclass[conference]{IEEEtran}" in paper_data["content_latex"]
    assert paper_data["docx_path"].endswith(".docx")
