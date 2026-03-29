import os

# Real-Time Agentic Architecture Registry (Phase 8)
# Each model now includes distillation flags for hyper-speed inference.
MODELS_CONFIG = {
    "nova-furry-xl": {"file": "novaFurryXL_ilV140.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "perfect-illustrious": {"file": "perfectrsbmixIllustrious_definitivelambda.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "gray-color": {"file": "graycolor_v17.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "scyrax-pastel": {"file": "scyraxPastelCore_v121.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "ani-detox": {"file": "aniDetox_sketchsmith.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "animij-v7": {"file": "animij_v7.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "swijtspot-no1": {"file": "swijtspot_no1.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "wai-illustrious": {"file": "waiIllustriousSDXL_v160.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "rin-anime-blend": {"file": "rinAnimeBlendArblend_v30.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "rin-anime-popcute": {"file": "rinAnimepopcute_v30.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "crystal-cuteness": {"file": "CrystalCuteness.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "veretoon-v10": {"file": "veretoon_v10.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    "chenkin-noob-xl": {"file": "ChenkinNoob-XL-v0.2-Rectified-Flow.safetensors", "arch": "sdxl", "modality": "image", "precision": "bf16", "scheduler": "FlowMatchEuler"},
    "nova-3d-cg-xl": {"file": "nova3DCGXL_ilV80.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16"},
    
    # Hyper-Distilled Models (Phase 8 Real-Time)
    "flux-schnell": {"file": "flux1-schnell.safetensors", "arch": "flux", "modality": "image", "precision": "bf16", "is_distilled": True, "guidance_distilled": True},
    "sdxl-lightning": {"file": "sdxl_lightning_8step.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16", "is_distilled": True},
    "hyper-illustrious": {"file": "hyperIllustrious_v1.safetensors", "arch": "sdxl", "modality": "image", "precision": "fp16", "is_distilled": True},
    
    # Video Modality
    "cogvideox-5b": {"file": "cogvideox_5b.safetensors", "arch": "cog", "modality": "video", "precision": "bf16"},
    "ltx-video": {"file": "ltx_video.safetensors", "arch": "ltx", "modality": "video", "precision": "bf16"}
}

# Standard Defaults for Phase 9 Architecture
MODELS = {k: v["file"] for k, v in MODELS_CONFIG.items()}
DEFAULT_MODEL = "wai-illustrious"

# Infrastructure Settings (Phase 9 Agentic)
LOCK_TIMEOUT = 1800  
UPSCALER_MODEL = "RealESRGAN_x4plus_anime_6B.pth"
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"

# Multi-Architecture Presets (Integrated Distillation Logic)
DEFAULT_SAMPLER_CONFIG = {
    "sdxl": {"steps": 30, "cfg": 7.0, "scheduler": "Euler a"},
    "sdxl_distilled": {"steps": 8, "cfg": 1.5, "scheduler": "Euler a"}, # Phase 9: Slightly more steps for distilled quality
    "flux": {"steps": 28, "cfg": 3.5, "scheduler": "FlowMatchEuler"}, 
    "flux_distilled": {"steps": 4, "cfg": 1.0, "scheduler": "FlowMatchEuler"}, 
    "video": {"steps": 30, "cfg": 6.0, "fps": 16, "num_frames": 24},
    "cog": {"steps": 50, "cfg": 6.0}, # Specialized video overrides
    "ltx": {"steps": 30, "cfg": 3.0}
}

# Post-Process Optimizations
FREEU_CONFIG = {
    "s1": 0.6,
    "s2": 0.4,
    "b1": 1.1,
    "b2": 1.2
}
