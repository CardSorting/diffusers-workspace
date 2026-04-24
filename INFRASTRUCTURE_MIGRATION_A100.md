# Infrastructure Migration: Consolidating to A100

This document outlines the migration from the tiered `A10G` (Standard) and `H100` (Ultra) GPU deployments to a consolidated `A100` (High Performance) architecture. 

## 1. Rationale
The previous infrastructure used a dual-tier approach:
- **A10G**: Cost-effective but limited performance for complex SDXL workflows.
- **H100**: Maximum performance but high operational cost (approx. 2-3x A100).

The **A100 (40GB)** tier was selected as the new production standard to provide near-H100 performance at a significant cost reduction, creating a sustainable "intermediate" tier for long-running generation services.

---

## 2. Infrastructure Inventory

### Decommissioned (Retired)
- **App Name**: `sdxl-multi-model-a10g`
- **App Name**: `sdxl-multi-model-h100`
- **Related Files**: `modal_sdxl_a10g.py`, `modal_sdxl_h100.py`, `test_h100_optimizations.py`

### New Production Baseline
- **App Name**: `sdxl-multi-model-a100`
- **GPU Tier**: `A100` (NVIDIA Ampere 40GB)
- **Primary Deployment File**: [modal_sdxl_a100.py](file:///Users/bozoegg/Desktop/diffusers-workspace/modal_sdxl_a100.py)
- **Primary Test Script**: [test_a100_optimizations.py](file:///Users/bozoegg/Desktop/diffusers-workspace/test_a100_optimizations.py)

---

## 3. API Entry Points

| Tier | Status | New Base URL |
| :--- | :--- | :--- |
| **A100** | **ACTIVE** | `https://mariecoderinc--sdxl-multi-model-a100-omniinferencea100-web.modal.run` |
| **H100** | RETIRED | N/A (Redirected to Documentation) |
| **A10G** | RETIRED | N/A (Redirected to Documentation) |

### Updated Swagger Endpoints
- **A100 API Docs**: `https://mariecoderinc--sdxl-multi-model-a100-omniinferencea100-web.modal.run/docs`

---

## 4. Technical Optimizations

The A100 deployment implements **Phase 11: OmniEngine Hardening**, retaining the advanced optimizations previously reserved for the H100:

1.  **DType Consistency**: Uses a recursive casting loop to ensure all pipeline components (VAEs, CLIP, UNet) use `fp16` or `bf16` consistently, eliminating "bias type mismatch" errors.
2.  **Flash Attention (SDPA)**: Leverages `torch.backends.cuda.enable_flash_sdp` for significant speedups on Ampere hardware.
3.  **TF32 Precision**: Enabled via `torch.backends.cuda.matmul.allow_tf32 = True` for high-throughput matrix multiplications.
4.  **BFloat16 Support**: Fully enabled for all models that support it (`target_dtype=torch.bfloat16`).

---

## 5. Deployment & Maintenance

### Deploying the App
To deploy or update the A100 service, run the following from the workspace root:
```bash
zsh -l -c "modal deploy modal_sdxl_a100.py"
```

### Verification
Always run the verification suite after a new deployment to confirm hardware integrity:
```bash
zsh -l -c "python3 test_a100_optimizations.py"
```

### Monitoring
Check job state using the `a100-jobs` Modal Dict or the web endpoint logs:
```bash
zsh -l -c "modal volume ls sdxl-model-volume" # Check generated images
```

---

## 6. Migration Checklist (Completed)

- [x] Create consolidated `modal_sdxl_a100.py`.
- [x] Stop legacy Modal apps (`a10g`, `h100`).
- [x] Update URLs in `ENDPOINT_DOCS.md`, `ASYNC_API_DOCUMENTATION.md`, and `CHENKIN_NOOB_XL_DOCS.md`.
- [x] Update all helper scripts (`test_inference.py`, `check_logs.py`, etc.) to point to A100.
- [x] Rename and update the H100 optimization test to A100.
- [x] Verify syntax and live inference on the new hardware.

---

> [!IMPORTANT]
> **API Clients**: External clients using the old URLs must be updated to the new A100 base URL immediately. The old endpoints have been stopped and will return connection errors.
