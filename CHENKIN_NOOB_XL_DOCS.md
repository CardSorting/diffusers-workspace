# ChenkinNoob-XL-V0.5 Endpoint Documentation

This document provides stable usage instructions for the **`chenkin-noob-xl`** model, utilizing the **Euler a** sampler with **VAE float32 stabilization**.

## Quick Reference

| Attribute | Value |
| :--- | :--- |
| **Model ID** | `chenkin-noob-xl` |
| **Weights File** | `ChenkinNoob-XL-V0.5.safetensors` |
| **Architecture** | SDXL (Stable VAE Mode) |
| **Status** | ![Active](https://img.shields.io/badge/Status-Active-brightgreen) |

## API Endpoints

| Tier | Base URL |
| :--- | :--- |
| **H100 (Ultra)** | `https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run` |
| **A10G (Standard)** | `https://mariecoderinc--sdxl-multi-model-a10g-model-web.modal.run` |

---

## Optimized Parameters (Stable Baseline)

The system automatically applies these optimized defaults to ensure structural integrity and prevent black image artifacts on H100 hardware:

*   **Sampler**: `Euler a`
*   **CFG Scale**: `5.5`
*   **Steps**: `28`
*   **Precision**: `bf16` (Model) / `fp32` (VAE)
*   **Hires-Fix**: `False`

---

## Usage Examples

### 1. Basic cURL (Async Submission)

```bash
curl -X POST "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "prompt": "1girl, solo, cinematic lighting, masterpiece, best quality, anime style",
       "model": "chenkin-noob-xl",
       "aspect_ratio": "1:1"
     }'
```

---

## Technical Stability Notes

> [!TIP]
> **VAE Stability Fix**: We have implemented a structural fix that forces the VAE decoder to run in `float32`. This resolves the "Black Image" or "NaN" issue commonly encountered when running SDXL models in half-precision on H100 tiers.

> [!IMPORTANT]
> **Rollback Confirmation**: This deployment represents a full structural rollback of previous audit attempts. It returns the pipeline to its cleanest, most stable form while maintaining the V0.5 technical weights.
