# ChenkinNoob-XL-V0.5 Endpoint Documentation

This document provides specialized usage instructions for the **`chenkin-noob-xl`** model, a high-performance Stable Diffusion XL model utilizing **Rectified Flow (RF)** for superior output quality.

## Quick Reference

| Attribute | Value |
| :--- | :--- |
| **Model ID** | `chenkin-noob-xl` |
| **Weights File** | `ChenkinNoob-XL-V0.5.safetensors` |
| **Architecture** | SDXL (Rectified Flow) |
| **Status** | ![Active](https://img.shields.io/badge/Status-Active-brightgreen) |

## API Endpoints

| Tier | Base URL |
| :--- | :--- |
| **H100 (Ultra)** | `https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run` |
| **A10G (Standard)** | `https://mariecoderinc--sdxl-multi-model-a10g-model-web.modal.run` |

---

## Optimized Parameters

The system automatically applies these optimized defaults if not manually specified:

*   **Scheduler**: `Euler a` (Recommended for V0.5)
*   **CFG Scale**: `5.5` (Optimal range 5.0 - 6.0)
*   **Steps**: `28` (Optimal balance of speed and quality)
*   **Hires-Fix**: `False` (Disabled by default)

---

## Usage Examples

### 1. Basic cURL (Async Submission)

```bash
curl -X POST "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "prompt": "1girl, solo, cinematic lighting, masterpiece, high quality, anime style",
       "model": "chenkin-noob-xl",
       "aspect_ratio": "16:9"
     }'
```

### 2. Python (Polling Implementation)

```python
import requests
import time

BASE_URL = "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run"

def generate_chenkin(prompt):
    # Submit Job
    resp = requests.post(f"{BASE_URL}/generate", json={
        "prompt": prompt,
        "model": "chenkin-noob-xl",
        "steps": 28,
        "cfg": 5.5,
        "scheduler": "Euler a"
    })
    job_id = resp.json()["job_id"]
    print(f"Job Initialized: {job_id}")

    # Poll Result
    while True:
        status_resp = requests.get(f"{BASE_URL}/result/{job_id}")
        
        if status_resp.headers.get("content-type") == "image/png":
            with open("chenkin_output.png", "wb") as f:
                f.write(status_resp.content)
            print("Successfully saved to chenkin_output.png")
            break
            
        data = status_resp.json()
        if data["status"] == "failed":
            print(f"Generation Failed: {data.get('error')}")
            break
        
        print(f"Status: {data['status']}...")
        time.sleep(2)

if __name__ == "__main__":
    generate_chenkin("Cybernetic forest with glowing flora, synthwave colors")
```

---

## Technical Notes

> [!TIP]
> **Rectified Flow Advantage**: This model typically requires fewer steps than standard SDXL models to achieve high fidelity. While `25` steps is recommended, you can experiment with as low as `15` steps for rapid prototyping.

> [!IMPORTANT]
> Always ensure the `scheduler` is set to `FlowMatchEuler` if you are overriding defaults manually. Other schedulers may produce noise or distorted images with this specific model architecture.
