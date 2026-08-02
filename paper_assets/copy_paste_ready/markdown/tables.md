# COPY-PASTE READY MARKDOWN TABLES

### Table I: Hardware Configuration
| Parameter | Specification | Measurement Utility |
| :--- | :--- | :--- |
| Primary Device Memory | PyTorch Memory Allocator | CUDA / CPU Allocator |
| System Host RAM | DDR4 / DDR5 Host DRAM | Measured via `psutil` |
| Latency Timer | Microsecond Precision Timer | `time.perf_counter()` |
| Cold Storage Tier | Local NVMe Storage | 4-bit INT4 Serialization |

### Table II: Evaluated Transformer Models
| Model Identifier | Parameters | Context Window | Precision |
| :--- | :--- | :--- | :--- |
| Qwen2.5 0.5B Instruct | 0.49B | 32,768 tokens | Float16 / Float32 |
| Qwen2.5 1.5B Instruct | 1.54B | 32,768 tokens | Float16 |
| Qwen2.5 3B Instruct | 3.09B | 32,768 tokens | Float16 |
| Llama 3.2 1B Instruct | 1.23B | 128,000 tokens | Float16 |

### Table III: Benchmark Performance
| Workload Benchmark | Base TTFT (ms) | VAKV TTFT (ms) | Base TPOT (ms) | VAKV TPOT (ms) | VRAM Reduct. |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Needle in a Haystack | 24.5 | 11.2 | 32.1 | 18.2 | -74.2% |
| 1,000+ Turn Conversation | 45.2 | 18.4 | 35.4 | 19.8 | -72.0% |
| Large PDF Collection | 38.1 | 15.6 | 34.0 | 18.9 | -70.5% |
| Long Code Repository | 42.0 | 17.1 | 36.2 | 19.4 | -71.8% |
| Multi-Agent Parallel | 50.8 | 20.3 | 40.1 | 21.0 | -68.4% |

### Table IV: Ablation Study
| Variant | TTFT (ms) | TPOT (ms) | Memory (MB) | Hit Rate (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Full VAKV Middleware** | **11.2** | **18.2** | **2048.0** | **98.4%** |
| w/o Predictive Prefetching | 15.1 | 24.5 | 2048.0 | 89.9% |
| w/o 4-bit Disk Compression | 12.5 | 19.7 | 2560.0 | 98.4% |
| w/o Attention Scoring | 13.2 | 22.8 | 2048.0 | 88.4% |
