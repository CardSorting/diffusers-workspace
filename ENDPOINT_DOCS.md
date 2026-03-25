# SDXL Modal Endpoint Documentation

## Overview
This service hosts Stable Diffusion XL models on Modal, accessible via a public HTTP Web Endpoint.

## Base URLs

| Tier | Description | Base URL |
|------|-------------|----------|
| **A10G** | Standard Performance | `https://mariecoderinc--sdxl-multi-model-a10g-model-web.modal.run` |
| **H100** | High Performance | `https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run` |

## Usage

### Web Endpoint (HTTP)

You can call the endpoint directly using HTTP GET requests.

**A10G:** `https://mariecoderinc--sdxl-multi-model-a10g-model-web.modal.run`
**H100:** `https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run`

#### Parameters (Query String)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `prompt` | `str` | **Required** | The text prompt for image generation. |
| `model` | `str` | `"wai-illustrious"` | The model to use. Options: `"wai-illustrious"`, `"nova-furry-xl"`, `"perfect-illustrious"`, `"gray-color"`, `"scyrax-pastel"`, `"ani-detox"`, `"animij-v7"`, `"swijtspot-no1"`, `"rin-anime-blend"`, `"rin-anime-popcute"`, `"chenkin-noob-xl"`, `"nova-3d-cg-xl"`. |
| `negative_prompt` | `str` | `""` | Items to exclude from the image. |
| `steps` | `int` | `30` | Number of inference steps. Recommended: 25-30. |
| `cfg` | `float` | `7.0` | Guidance scale. Recommended: 5.0-7.0. |
| `scheduler` | `str` | `"Euler a"` | Scheduler logic. Options: `"Euler a"`, `"DPM++ 2M Karras"`, `"FlowMatchEuler"`. |

> **Note:** The `"nova-furry-xl"` model automatically prepends specific quality and activation tags to your prompt.
> **Note:** The `"wai-illustrious"` model enforces specific quality tags (`masterpiece, best quality...`) and enables a custom High-Res Fix workflow (Upscale 1.5x -> Img2Img) by default.
> **Note:** The `"chenkin-noob-xl"` model is specialized for Rectified Flow (RF). It defaults to `FlowMatchEuler` scheduler, `steps=25`, and `cfg=4.0` for optimal quality. Standard High-Res fix is disabled by default for this model.
> **Note:** The `"nova-3d-cg-xl"` model is optimized for 3D/CGI aesthetics. It enables High-Res Fix by default and adds 3D-specific quality enhancers to the prompt.

#### Example: API Request (A10G)
```bash
curl -o output.png "https://mariecoderinc--sdxl-multi-model-a10g-model-web.modal.run?prompt=cyberpunk%20cat&model=wai-illustrious&steps=30"
```

#### Swagger UI
Interactive API documentation (Swagger UI):
- **A10G**: `https://mariecoderinc--sdxl-multi-model-a10g-model-web.modal.run/docs`
- **H100**: `https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run/docs`

---

## Python Client (Modal API)
Alternatively, you can still use the Modal Python client for internal usage.

```python
import modal

def generate_image():
    Model = modal.Cls.lookup("sdxl-multi-model", "Model")
    image_bytes = Model().run_inference.remote(
        prompt="A photo of a cyberpunk city",
        scheduler="DPM++ 2M Karras",
        steps=30,
        cfg=7.0
    )
    with open("output_rpc.png", "wb") as f:
        f.write(image_bytes)
```
