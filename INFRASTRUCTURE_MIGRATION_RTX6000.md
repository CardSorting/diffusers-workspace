# Infrastructure Migration: Consolidating to RTX-PRO-6000

This document outlines the migration from the `A100` GPU deployment to the consolidated `RTX-PRO-6000` (High Performance & Large Capacity) architecture.

## 1. Rationale
The previous standard was the A100 (40GB) tier. While reliable, the **NVIDIA RTX Pro 6000** (Blackwell architecture, 96GB GDDR7 VRAM) offers:
- Double the VRAM capacity (96GB vs 40GB), which dramatically increases space for large models, concurrent workers, and high-resolution video generation.
- Significant memory bandwidth improvements (GDDR7), resulting in lower latency and higher generation throughput.
- Extremely competitive pricing on Modal ($0.000842/sec), making it highly cost-effective relative to A100 or H100 tiers.

---

## 2. Infrastructure Inventory

### Decommissioned (Retired)
- **App Name**: `sdxl-multi-model-a100`
- **Related Files**: `modal_sdxl_a100.py`, `test_a100_optimizations.py`

### New Production Baseline
- **App Name**: `sdxl-multi-model-rtx6000`
- **GPU Tier**: `RTX-PRO-6000` (NVIDIA Blackwell 96GB)
- **Primary Deployment File**: [modal_sdxl_rtx6000.py](file:///Users/bozoegg/Desktop/diffusers-workspace/modal_sdxl_rtx6000.py)
- **Primary Test Script**: [test_rtx6000_optimizations.py](file:///Users/bozoegg/Desktop/diffusers-workspace/test_rtx6000_optimizations.py)

---

## 3. API Entry Points

| Tier | Status | New Base URL |
| :--- | :--- | :--- |
| **RTX6000** | **ACTIVE** | `https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run` |
| **A100** | RETIRED | N/A (Stopped) |

### Updated Swagger Endpoints
- **RTX6000 API Docs**: `https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run/docs`

---

## 4. Technical Optimizations

The RTX6000 deployment inherits and expands the **Phase 12: OmniEngine Hardening** features:

1.  **DType Consistency**: Uses a recursive casting loop to ensure all pipeline components (VAEs, CLIP, UNet) use `fp16` or `bf16` consistently, eliminating mismatch errors.
2.  **Flash Attention (SDPA)**: Leverages PyTorch's native SDPA for significant speedups on modern architectures.
3.  **TF32 Precision**: Enabled via `torch.backends.cuda.matmul.allow_tf32 = True` for high-throughput matrix multiplications.
4.  **BFloat16 Support**: Fully enabled for all models that support it (`target_dtype=torch.bfloat16`).
5.  **96GB VRAM Headroom**: Provides ample memory space to cache multiple models concurrently on the same GPU container, avoiding cold starts.

---

## 5. Deployment & Maintenance

### Deploying the App
To deploy or update the RTX6000 service, run the following from the workspace root:
```bash
zsh -l -c "modal deploy modal_sdxl_rtx6000.py"
```

### Verification
Always run the verification suite after a new deployment to confirm hardware integrity:
```bash
zsh -l -c "python3 test_rtx6000_optimizations.py"
```

### Monitoring
Check job state using the `rtx6000-jobs` Modal Dict or the web endpoint logs:
```bash
zsh -l -c "modal volume ls sdxl-model-volume" # Check generated images
```

---

## 6. Migration Checklist (Completed)

- [x] Add support for `rtx6000_optimizations` to `common/engine.py`.
- [x] Create consolidated `modal_sdxl_rtx6000.py`.
- [x] Update URLs in `ENDPOINT_DOCS.md` and `CHENKIN_NOOB_XL_DOCS.md`.
- [x] Update all helper scripts (`test_inference.py`, `check_logs.py`, `check_ping_logs.py`, `test_4_images.py`, `test_comprehensive_live.py`, `test_new_models_visual.py`, `test_live_endpoint.py`) to point to RTX6000.
- [x] Port throughput/concurrency test script from H100 to RTX6000.
- [x] Verify syntax and local compilation.
- [ ] Deploy and verify live inference on the new hardware.

---

> [!IMPORTANT]
> **API Clients**: External clients using the old URLs must be updated to the new RTX6000 base URL immediately. The old endpoints have been stopped and will return connection errors.
