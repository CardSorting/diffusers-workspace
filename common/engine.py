import os
import io
import threading
import gc
import time
import uuid
import sys
import torch
from collections import OrderedDict
from typing import Optional, Literal, Union
from PIL import Image

# Phase 7 Package Imports
from .config import MODELS_CONFIG, MODELS, DEFAULT_MODEL, LOCK_TIMEOUT, UPSCALER_MODEL, UPSCALER_URL, FREEU_CONFIG, DEFAULT_SAMPLER_CONFIG
from .logger import log

def build_image(python_version="3.12", common_dir=None):
    """
    Omni-Modal Build Factory (Phase 7).
    Standardizes the environment across A10G and H100 workers.
    """
    import modal
    if common_dir is None:
        common_dir = os.path.dirname(os.path.abspath(__file__))
    
    return (
        modal.Image.from_registry(f"nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python=python_version)
        .env({
            "TORCH_CUDNN_V8_API_ENABLED": "1", 
            "PYTHONPATH": "/root:/root/common",
            "REFRESH_TAG": "2026-03-29-omni"
        })
        .apt_install("libgl1", "libglib2.0-0", "git", "ffmpeg")
        .pip_install("numpy", "Cython", "setuptools", "wheel", "packaging", "ninja")
        .pip_install(
            "torch", 
            "torchvision", 
            "transformers", 
            "diffusers[torch,audio,vision]==0.34.0", 
            "accelerate", 
            "safetensors",
            "fastapi[standard]",
            "psutil",
            "taesd",
            "torchao",
            "opencv-python"
        )
        .add_local_dir(common_dir, remote_path="/root/common")
    )

def log_resource_usage(tag: str = ""):
    """Logs current RAM and VRAM usage with structured logging."""
    try:
        import psutil
        import torch
        
        ram = psutil.virtual_memory()
        ram_usage = f"{ram.used / (1024**3):.2f}/{ram.total / (1024**3):.2f} GB ({ram.percent}%)"
        
        vram_status = "N/A"
        if torch.cuda.is_available():
            vram_alloc = torch.cuda.memory_allocated() / (1024**3)
            vram_res = torch.cuda.memory_reserved() / (1024**3)
            vram_status = f"{vram_alloc:.2f}GB alloc / {vram_res:.2f}GB res"
            
        log.info(f"[Telemetry] {tag} | RAM: {ram_usage} | VRAM: {vram_status}")
    except Exception as e:
        log.error(f"[Telemetry] Error logging resources: {e}")

class OmniEngine:
    """The Ultimate Evolution (Phase 7): A modality-agnostic generation platform."""
    
    def __init__(self, model_volume, semaphore_limit: int = 1):
        self.lock = threading.Semaphore(semaphore_limit) 
        self.current_model = None
        self.current_arch = None
        self.current_modality = None
        self.pipe = None
        self.loaded_models = OrderedDict() # Cache for models in CPU RAM (LRU)
        self.model_volume = model_volume
        self.taesd = None # Tiny VAE Cache

    def _verify_integrity(self, path: str, model_name: str) -> bool:
        if not os.path.exists(path): return False
        try:
            size = os.path.getsize(path)
            min_size = 100 * 1024 * 1024 if model_name != "upscaler" else 10 * 1024 * 1024
            if size < min_size:
                log.warning(f"[Integrity] File {path} too small: {size} bytes.")
                return False
            return True
        except Exception as e:
            log.error(f"[Integrity] Error checking {path}: {e}")
            return False

    def _get_pipeline_class(self, arch: str, modality: str):
        """Phase 6 & 7: Universal Factory for Pipeline Classes (Image + Video)."""
        from diffusers import (
            StableDiffusionXLPipeline, 
            FluxPipeline, 
            StableDiffusion3Pipeline,
            CogVideoXPipeline,
            LTXVideoPipeline
        )
        mapping = {
            "sdxl": StableDiffusionXLPipeline,
            "flux": FluxPipeline,
            "sd3": StableDiffusion3Pipeline,
            "cog": CogVideoXPipeline,
            "ltx": LTXVideoPipeline
        }
        return mapping.get(arch)

    def _load_model_pipeline(self, model_name: str, defer_gpu_move: bool = False, enable_h100_optimizations: bool = False):
        """Unified loader for all architectures and modalities."""
        gc.collect()
        torch.cuda.empty_cache()
        
        # Ultra-Modernization: Enable TF32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        config = MODELS_CONFIG.get(model_name)
        if not config and model_name != "upscaler":
            raise ValueError(f"Model '{model_name}' not found in registry.")

        filename = config["file"] if model_name != "upscaler" else UPSCALER_MODEL
        vol_path = f"/mnt/vol/{filename}"
        nfs_path = f"/mnt/nfs/{filename}"
        
        load_path = vol_path if self._verify_integrity(vol_path, model_name) else (nfs_path if self._verify_integrity(nfs_path, model_name) else None)
        
        if not load_path:
             raise FileNotFoundError(f"Model {filename} not found.")

        if model_name == "upscaler": return "VOLUME" 

        arch = config["arch"]
        modality = config["modality"]
        dtype = torch.bfloat16 if (config["precision"] == "bf16" or enable_h100_optimizations) else torch.float16

        if self.pipe is not None:
            log.info(f"Evicting current model '{self.current_model}' (Arch: {self.current_arch}, Modality: {self.current_modality})...")
            self.pipe.to("cpu")
            self.loaded_models[self.current_model] = (self.pipe, self.current_arch, self.current_modality)
            self.pipe = None
            
        torch.cuda.empty_cache()

        if model_name in self.loaded_models:
             log.info(f"Restoring {model_name} from CPU cache...")
             self.pipe, self.current_arch, self.current_modality = self.loaded_models.pop(model_name)
             self.pipe.to("cuda")
             self.current_model = model_name
             return "CACHE"

        log.info(f"Loading {model_name} (Arch: {arch}, Modality: {modality}, DType: {dtype})...")
        pipe_cls = self._get_pipeline_class(arch, modality)
        
        # Phase 4 & 6 & 7: Optimized Loading with mmap and modality detection
        self.pipe = pipe_cls.from_single_file(
            load_path,
            torch_dtype=dtype,
            use_safetensors=True,
            mmap=True
        ) or pipe_cls.from_pretrained(load_path, torch_dtype=dtype) # Fallback if single file not supported for all video types
        
        if modality == "video":
             # Phase 7: Video-scale VRAM Management
             log.info("[Phase 7] Enabling Sequential Offload and Tiled VAE for Video modality...")
             self.pipe.enable_sequential_cpu_offload()
             self.pipe.enable_vae_tiling()
        else:
             self.pipe.to("cuda")

        # Phase 4 & 5 & 6 & 7: Post-load Hardware Optimizations
        if arch == "sdxl":
             self.pipe.enable_freeu(**FREEU_CONFIG)
             self.pipe.enable_pag()
             self.pipe.enable_sag()
             
             if enable_h100_optimizations:
                  from torchao.quantization import quantize_, float8_weight_only
                  quantize_(self.pipe.unet, float8_weight_only())
                  self.pipe.unet = torch.compile(self.pipe.unet, mode="max-autotune", fullgraph=True)
        
        elif arch in ["flux", "cog", "ltx"] and enable_h100_optimizations:
             # Next-gen Transformer optimizations (FP8 and compile)
             from torchao.quantization import quantize_, float8_weight_only
             target_module = getattr(self.pipe, "transformer", None)
             if target_module:
                  quantize_(target_module, float8_weight_only())
                  setattr(self.pipe, "transformer", torch.compile(target_module, mode="max-autotune", fullgraph=True))

        self.current_model = model_name
        self.current_arch = arch
        self.current_modality = modality
        log.info(f"Successfully initialized '{model_name}' OmniEngine.")
        return "DISK"

    def generate(self, prompt: str, model_name: str = DEFAULT_MODEL, **kwargs) -> Union[bytes, list]:
        """Omni-Modal Inference Entry Point. Phase 8: Real-Time Instant Mode."""
        from .nova_utils import get_model_config
        
        m_config = MODELS_CONFIG.get(model_name, {"arch": "sdxl", "modality": "image"})
        arch = m_config["arch"]
        is_distilled = m_config.get("is_distilled", False)
        guidance_distilled = m_config.get("guidance_distilled", False)
        
        heuristics = get_model_config(model_name, prompt, kwargs.get("negative_prompt", ""))
        
        # Phase 8: Select optimal sampler preset
        preset_key = f"{arch}_distilled" if is_distilled and f"{arch}_distilled" in DEFAULT_SAMPLER_CONFIG else arch
        sampler_preset = DEFAULT_SAMPLER_CONFIG.get(preset_key, DEFAULT_SAMPLER_CONFIG.get(m_config["modality"], {}))
        
        with self.lock:
            if self.current_model != model_name:
                self._load_model_pipeline(model_name)

            log.info(f"[Inference] Executing | Arch: {self.current_arch} | InstantMode: {is_distilled}")
            
            if self.current_modality == "video":
                # Video Path (Phase 7)
                output = self.pipe(
                    prompt=heuristics["prompt"],
                    negative_prompt=heuristics["negative_prompt"],
                    num_frames=kwargs.get("num_frames", sampler_preset.get("num_frames", 24)),
                    num_inference_steps=kwargs.get("steps", sampler_preset.get("steps", 30)),
                    guidance_scale=kwargs.get("cfg", sampler_preset.get("cfg", 6.0)),
                    width=kwargs.get("width", 720),
                    height=kwargs.get("height", 480),
                )
                return output.frames
            else:
                # Image Path (Phase 8 Instant Mode)
                # If guidance_distilled, we use cfg=1.0 to trigger the one-pass optimization in diffusers
                effective_cfg = 1.0 if guidance_distilled else kwargs.get("cfg", sampler_preset.get("cfg", 7.0))
                effective_steps = kwargs.get("steps", sampler_preset.get("steps", 30))
                
                output = self.pipe(
                    prompt=heuristics["prompt"],
                    negative_prompt=heuristics["negative_prompt"] if (self.current_arch != "flux" and not guidance_distilled) else None,
                    num_inference_steps=effective_steps,
                    guidance_scale=effective_cfg,
                    width=kwargs.get("width", 1024),
                    height=kwargs.get("height", 1024),
                    **{k: v for k, v in kwargs.items() if k in ["pag_scale", "sag_scale"]}
                )
                
                img_byte_arr = io.BytesIO()
                output.images[0].save(img_byte_arr, format='PNG')
                return img_byte_arr.getvalue()
