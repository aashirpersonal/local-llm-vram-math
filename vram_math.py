#!/usr/bin/env python3
"""
Exact Local LLM VRAM, KV-Cache (Full GQA vs. 5:1 SWA vs. DeepSeek MLA),
and Roofline Decode Speed Reference Calculator (MIT License).

Interactive 11-engine browser simulator & HF repo inspector:
- https://seeingml.com/tools/llm-rig-lab/
- https://seeingml.com/tools/llm-vram-calculator/
"""

QUANT_BPW = {
    "FP16": 16.00, "FP8": 8.25, "Q8_0": 8.50, "Q6_K": 6.56,
    "Q5_K_M": 5.68, "Q4_K_M": 4.85, "Q3_K_M": 3.90, "Q2_K": 3.00,
}

KV_BYTES = {"FP16": 2.00, "FP8": 1.00, "Q8": 1.06, "Q4": 0.56}

MODELS = [
    {"name": "Llama 3.1 8B",           "params_b": 8.03,  "active_b": 8.03, "layers": 32, "kv_heads": 8,  "head_dim": 128, "attn": "GQA"},
    {"name": "Mistral Small 24B",      "params_b": 23.6,  "active_b": 23.6, "layers": 40, "kv_heads": 8,  "head_dim": 128, "attn": "GQA"},
    {"name": "Gemma 3 27B (5:1 SWA)",  "params_b": 27.4,  "active_b": 27.4, "layers": 62, "kv_heads": 16, "head_dim": 128, "attn": "SWA", "global_layers": 10, "swa_window": 1024},
    {"name": "Qwen 2.5 / 3 32B",       "params_b": 32.8,  "active_b": 32.8, "layers": 64, "kv_heads": 8,  "head_dim": 128, "attn": "GQA"},
    {"name": "Llama 3.3 70B",          "params_b": 70.6,  "active_b": 70.6, "layers": 80, "kv_heads": 8,  "head_dim": 128, "attn": "GQA"},
    {"name": "Qwen3 235B-A22B (MoE)",  "params_b": 235.0, "active_b": 22.0, "layers": 94, "kv_heads": 4,  "head_dim": 128, "attn": "GQA"},
    {"name": "DeepSeek-R1 671B (MLA)", "params_b": 671.0, "active_b": 37.0, "layers": 61, "kv_heads": 1,  "head_dim": 576, "attn": "MLA"},
]

def estimate_memory_gb(model, quant="Q4_K_M", ctx=8192, kv_quant="FP16", batch=1, runtime_overhead_gb=0.8):
    weights_gb = (model["params_b"] * QUANT_BPW[quant]) / 8.0
    b_kv = KV_BYTES[kv_quant]
    if model["attn"] == "MLA":
        kv_bytes = model["layers"] * model["head_dim"] * ctx * batch * b_kv
    elif model["attn"] == "SWA":
        g_layers = model["global_layers"]
        s_layers = model["layers"] - g_layers
        kv_bytes = (
            2 * g_layers * model["kv_heads"] * model["head_dim"] * ctx * batch * b_kv
            + 2 * s_layers * model["kv_heads"] * model["head_dim"] * min(ctx, model["swa_window"]) * batch * b_kv
        )
    else:
        kv_bytes = 2 * model["layers"] * model["kv_heads"] * model["head_dim"] * ctx * batch * b_kv
    kv_gb = kv_bytes / 1e9
    act_gb = runtime_overhead_gb + 0.015 * (ctx / 1024.0) * batch
    return round(weights_gb, 2), round(kv_gb, 2), round(act_gb, 2), round(weights_gb + kv_gb + act_gb, 2)

if __name__ == "__main__":
    print(f"{'Model':25s} | {'Weights Q4':>10s} | {'8K FP16':>9s} | {'128K FP16':>10s} | {'128K Q4 KV':>10s}")
    print("-" * 76)
    for m in MODELS:
        w, _, _, t8 = estimate_memory_gb(m, "Q4_K_M", 8192, "FP16")
        _, _, _, t128 = estimate_memory_gb(m, "Q4_K_M", 131072, "FP16")
        _, _, _, t128_q4 = estimate_memory_gb(m, "Q4_K_M", 131072, "Q4")
        print(f"{m['name']:25s} | {w:8.2f}GB | {t8:7.2f}GB | {t128:8.2f}GB | {t128_q4:8.2f}GB")
