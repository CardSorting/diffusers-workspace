# ChenkinNoob-XL-V0.5 Endpoint Documentation

This document provides stable usage instructions for the **`chenkin-noob-xl`** model, restored to its production baseline within the **Omni Engine V5.2**.

## Quick Reference

| Attribute | Value |
| :--- | :--- |
| **Model ID** | `chenkin-noob-xl` |
| **Weights File** | `ChenkinNoob-XL-V0.5.safetensors` |
| **Architecture** | SDXL (Hardened Baseline) |
| **Engine Version** | 5.2 (Stability Hardened) |
| **Status** | ![Active](https://img.shields.io/badge/Status-Active-brightgreen) |

## API Endpoint

| Tier | Base URL |
| :--- | :--- |
| **RTX6000** | `https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run` |

---

## Optimized Parameters (Hardened Stable)

The system automatically applies these optimized defaults to ensure structural integrity and prevent the "fried" output artifacts:

*   **Sampler**: `Euler a`
*   **CFG Scale**: `4.0` (Refined to prevent over-saturation)
*   **Steps**: `28`
*   **Precision**: `fp16` (Consistent across all modules)
*   **Warmup Cycle**: `Disabled` (Immediate job execution)
*   **Hires-Fix**: `False`

---

## Technical Stability Notes

> [!TIP]
> **DType Consistency Hardening**: Instead of manual type overrides, the Omni Engine now uses a recursive casting loop that ensures all pipeline components, weights, and biases match the target precision (`fp16`). This resolves the `c10::BFloat16` vs `float` mismatch error seen on Modal's high-performance hardware.

> [!IMPORTANT]
> **Final Structural Rollback**: All experimental features (PAG, SAG, CLIP Skip) have been removed. The pipeline is in its cleanest, most stable form. Quality boosters (like "aesthetic", "year 2026") have also been removed to allow the model's natural aesthetic to shine.

---

## Usage Example

### Basic cURL (Async Submission)

```bash
curl -X POST "https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "prompt": "1girl, solo, cinematic lighting, masterpiece, best quality, anime style",
       "model": "chenkin-noob-xl",
       "aspect_ratio": "1:1"
     }'
```

