# Why "Params × Bits / 8" Fails in 2026: Exact Local LLM VRAM, KV Cache (GQA vs. SWA vs. MLA) & Bandwidth Math

If you have ever downloaded a 4-bit quantized open-weight LLM expecting it to fit comfortably on a 24 GB or 32 GB GPU — only to watch it OOM or crawl at 3 tokens/sec — you ran into the gap between naive weight math (`Params × Bits / 8`) and how modern 2026 transformers actually consume memory.

In practice, three factors separate a smooth 70+ tok/s local setup from an out-of-memory crash:
1. **Effective quantization overhead** (block scales, zero-points, and unquantized embeddings/norms)
2. **Attention architecture KV-cache scaling** (**Full GQA** vs. **5:1 Sliding Window Attention** vs. **DeepSeek MLA**)
3. **The GPU-to-DDR5 memory bandwidth cliff** during single-user autoregressive decode

Below is the exact breakdown across flagship 2026 open-weight models and consumer hardware — plus links to our free, zero-signup interactive browser calculators where you can test your own rig and paste any Hugging Face repo.

---

## 1. Weight Memory: Why `Q4_K_M` Isn't 4.0 Bits/Param

In GGUF and modern 4-bit formats, tensor blocks store per-group scale factors, and sensitive layers (`embed_tokens`, `lm_head`, norms, and attention projections in mixed-precision quants) stay at higher precision:

| Quantization | Nominal Bits | Effective Avg Bits/Param | 32B Model Weights | 70B Model Weights |
|---|---:|---:|---:|---:|
| `FP16 / BF16` | 16.0 | ~16.00 bpw | 65.6 GB | 141.2 GB |
| `Q8_0` | 8.0 | ~8.50 bpw | 34.9 GB | 75.0 GB |
| `Q6_K` | 6.0 | ~6.56 bpw | 26.9 GB | 57.9 GB |
| `Q5_K_M` | 5.0 | ~5.68 bpw | 23.3 GB | 50.1 GB |
| `Q4_K_M` | 4.0 | ~4.85 bpw | 19.9 GB | 42.8 GB |
| `Q3_K_M` | 3.0 | ~3.90 bpw | 16.0 GB | 34.4 GB |

That extra `0.85 bpw` on `Q4_K_M` adds **+3.5 GB** on a 32B model and **+7.5 GB** on a 70B model — often enough by itself to push a tight fit over a 24 GB or 48 GB VRAM ceiling.

*(Explore how block quantization and outlier precision affect quality & VRAM in our interactive guide: [LLM Quantization Explained Visually](https://seeingml.com/learn/llm-quantization/).)*

---

## 2. The 128K Context Cliff: Full GQA vs. 5:1 SWA vs. DeepSeek MLA

During long-context coding or RAG sessions, the **KV cache** frequently grows larger than the model weights themselves. Crucially, modern 2026 architectures do **not** scale KV cache the same way:

- **Full Grouped-Query Attention (Llama 3.3, Qwen 2.5 / Qwen 3, Mistral Small):** Every transformer layer caches full K and V tensors for every token in the context window:
  `KV_GQA = 2 × n_layers × n_kv_heads × head_dim × context × batch × bytes_per_elem`
- **5:1 Sliding Window Attention (Gemma 3 27B):** 5 out of every 6 layers clamp their KV window to `1,024` tokens, while only 10 global layers scale linearly with full context — slashing 128K KV cache by **>80%**.
- **Multi-Head Latent Attention (DeepSeek-V3 / DeepSeek-R1):** Caches a single low-rank compressed latent vector (`576` dims per layer) instead of full K/V heads — slashing 128K KV cache by **>90%**.

Here is the real memory comparison at `Q4_K_M` weights (including runtime/activation overhead):

| Model | Active Params | Attention | Weights (`Q4_K_M`) | KV @ 128K (`FP16`) | Total @ 8K | Total @ 32K | Total @ 128K (`FP16 KV`) | Total @ 128K (`Q4 KV`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Llama 3.1 8B** | 8.0B | GQA | 4.87 GB | 17.18 GB | 6.86 GB | 10.44 GB | 24.77 GB | **12.40 GB** |
| **Mistral Small 24B** | 23.6B | GQA | 14.31 GB | 21.47 GB | 16.57 GB | 20.96 GB | 38.50 GB | **23.04 GB** |
| **Gemma 3 27B** | 27.4B | **5:1 SWA** | 16.61 GB | **11.17 GB** | 18.64 GB | 21.01 GB | 30.50 GB | **22.46 GB** |
| **Qwen 2.5 / 3 32B** | 32.8B | GQA | 19.88 GB | 34.36 GB | 22.95 GB | 29.75 GB | 56.96 GB | **32.23 GB** |
| **Llama 3.3 70B** | 70.6B | GQA | 42.80 GB | 42.95 GB | 46.41 GB | 54.82 GB | 88.47 GB | **57.55 GB** |
| **Qwen3 235B-A22B** | 22.0B (MoE) | GQA | 142.47 GB | 25.23 GB | 144.97 GB | 150.06 GB | 170.42 GB | **152.25 GB** |
| **DeepSeek-R1 671B** | 37.0B (MoE) | **MLA** | 406.79 GB | **9.21 GB** | 408.29 GB | 410.38 GB | 418.72 GB | **412.09 GB** |

**Two striking takeaways:**
1. **Gemma 3 27B (`5:1 SWA`) fits on a single 24 GB RTX 4090 even at 128K context (`22.46 GB` with `Q4` KV cache)**, whereas a full-GQA 32B model needs `56.96 GB` in `FP16` KV (`32.23 GB` in `Q4` KV).
2. **DeepSeek-R1 671B** uses *less* KV cache at 128K context (`9.21 GB`) than **Llama 3.1 8B** (`17.18 GB`) because of MLA compression!

*(See how KV cache blocks fill up and why prefix/KV quantization works in our visual lab: [KV Cache & Context Window Explained Visually](https://seeingml.com/learn/kv-cache-context-window/).)*

---

## 3. Roofline Decode Speed: Why Spilling 20% to DDR5 Kills `tok/s`

Single-user token generation (`batch = 1`) is overwhelmingly **memory-bandwidth bound**. For every output token, the engine must stream all **active** weights plus the KV cache from memory:

```text
tok/s ≈ η × Memory_Bandwidth_GBs / (Active_Weights_GB + KV_Cache_GB)
```

where `η ≈ 0.72–0.82` is real-world decode kernel efficiency.

When a model fits cleanly in VRAM, an **RTX 5090 (`1,792 GB/s`)** flies at **68–95 tok/s** on 24B–32B models. The moment even 20–35% of layers overflow onto system **DDR5 RAM (`~75 GB/s` — a 24× slower bus)**, every single token waits on the DDR5 bottleneck:

| Model (`Q4_K_M`, 8K ctx, `Q8` KV) | RTX 4060 Ti 16GB | RTX 4090 24GB | RTX 5090 32GB | Dual RTX 3090 (48GB) | Mac Studio M4 Max 128GB | DGX Spark 128GB |
|---|---|---|---|---|---|---|
| **Llama 3.1 8B** | 41.3 tok/s (VRAM ✓) | 148.3 tok/s (VRAM ✓) | 263.6 tok/s (VRAM ✓) | 123.9 tok/s (VRAM ✓) | 78.3 tok/s (VRAM ✓) | 39.2 tok/s (VRAM ✓) |
| **Mistral Small 24B** | 11.9 tok/s (6% RAM) | 53.7 tok/s (VRAM ✓) | 95.5 tok/s (VRAM ✓) | 44.9 tok/s (VRAM ✓) | 28.4 tok/s (VRAM ✓) | 14.2 tok/s (VRAM ✓) |
| **Gemma 3 27B (SWA)** | 7.4 tok/s (19% RAM) | 46.9 tok/s (VRAM ✓) | 83.3 tok/s (VRAM ✓) | 39.2 tok/s (VRAM ✓) | 24.8 tok/s (VRAM ✓) | 12.4 tok/s (VRAM ✓) |
| **Qwen 2.5 / 3 32B** | 4.4 tok/s (35% RAM) | 38.4 tok/s (VRAM ✓) | 68.2 tok/s (VRAM ✓) | 32.1 tok/s (VRAM ✓) | 20.3 tok/s (VRAM ✓) | 10.1 tok/s (VRAM ✓) |
| **Llama 3.3 70B** | 1.3 tok/s (70% RAM) | 1.8 tok/s (53% RAM) | 3.0 tok/s (35% RAM) | 15.1 tok/s (tight split) | 9.6 tok/s (VRAM ✓) | 4.8 tok/s (VRAM ✓) |

**Practical rule of thumb:** Dropping one weight quant (`Q5_K_M` → `Q4_K_M`) or enabling `Q8`/`Q4` KV cache to stay 100% GPU-resident almost always beats leaving a higher quant partially spilled into DDR5 RAM.

*(Dive deeper into layer splitting, MoE expert offloading, and multi-GPU interconnects in [GPU Offloading & Parallelism Explained Visually](https://seeingml.com/learn/gpu-offloading-parallelism/).)*

---

## Try It Live on Your Own Rig (Free, Zero Signup)

We built interactive, client-side tools so you don't have to hand-calculate mixed multi-GPU splits, PCIe/OCuLink bottlenecks, or 11-engine flag combinations:

- **[SeeingML LLM Rig Lab](https://seeingml.com/tools/llm-rig-lab/):** Simulate **150+ open-weight LLMs** across **125 GPUs, Apple Silicon Macs, DGX Spark, Strix Halo, and heterogeneous multi-GPU rigs** across **11 inference engines** (`llama.cpp`, `Ollama`, `ik_llama.cpp`, `Strata`, `Basalt`, `MLX`, `ExLlamaV3`, `KTransformers`, `vLLM`, `SGLang`, `TensorRT-LLM`), complete with 1-click CLI commands and 24/7 Cloud VPS vs. Buy break-even math.
- **[SeeingML LLM VRAM Calculator](https://seeingml.com/tools/llm-vram-calculator/):** Paste any Hugging Face repo ID to inspect its live `config.json` and safetensors headers directly in your browser (inference, LoRA, QLoRA, and ZeRO/FSDP training memory).
- **[Interactive Hugging Face Space](https://huggingface.co/spaces/SeeingML/seeingml-llm-vram-rig-lab):** Test all four SeeingML calculators directly inside Hugging Face Spaces.
- **[48 Visual ML & LLM Guides (176 Interactive Browser Labs)](https://seeingml.com/learn/):** Visual, interactive explainers for Transformers, Self-Attention, KV Cache, Prompt Caching, Quantization, LoRA, MoE, and Local LLM Hardware.


---

## Reproducible Code & Datasets in This Repository

- [`vram_math.py`](vram_math.py) — zero-dependency Python 3 script implementing GQA, 5:1 SWA, and MLA KV-cache formulas.
- [`local-llm-vram-kv-cache-math.ipynb`](local-llm-vram-kv-cache-math.ipynb) — full Jupyter notebook with stacked VRAM cliff charts (also runnable online on [Kaggle](https://www.kaggle.com/code/muhammadaashirirshad/local-llm-vram-kv-cache-decode-speed-math)).
- [`local_llm_vram_kv_cache_2026.csv`](local_llm_vram_kv_cache_2026.csv) — 8K / 32K / 128K memory reference table (`FP16` vs. `Q4` KV cache).
- [`local_llm_hardware_decode_matrix_2026.csv`](local_llm_hardware_decode_matrix_2026.csv) — roofline `tok/s` estimates across RTX 4060 Ti, RTX 4090, RTX 5090, Dual RTX 3090, Mac Studio M4 Max, and DGX Spark.

```bash
python3 vram_math.py
```

License: MIT
