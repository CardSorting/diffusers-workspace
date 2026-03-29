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
    Omni-Modal Build Factory (Phase 9 - Ultimate).
    Standardizes the environment with Torch 2.11 and Diffusers 0.37.
    """
    import modal
    if common_dir is None:
        common_dir = os.path.dirname(os.path.abspath(__file__))
    
    return (
        modal.Image.from_registry(f"nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python=python_version)
        .env({
            "TORCH_CUDNN_V8_API_ENABLED": "1", 
            "PYTHONPATH": "/root:/root/common",
            "REFRESH_TAG": "2026-03-31-omni-p10-ultra-v2-coldstart-opt",
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "TORCHINDUCTOR_CACHE_DIR": "/mnt/nfs/inductor_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1"
        })
        .apt_install("libgl1", "libglib2.0-0", "git", "ffmpeg")
        .pip_install("numpy", "Cython", "setuptools", "wheel", "packaging", "ninja")
        .pip_install(
            "torch==2.11.0", 
            "torchvision==0.26.0", 
            "transformers==5.4.0", 
            "diffusers[torch,audio,vision]==0.37.1", 
            "accelerate==1.13.0", 
            "safetensors",
            "fastapi[standard]",
            "psutil",
            "opencv-python",
            "torchao==0.16.0",
            "peft",
            "bitsandbytes",
            "huggingface_hub[hf_transfer]"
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
            LTXPipeline
        )
        mapping = {
            "sdxl": StableDiffusionXLPipeline,
            "flux": FluxPipeline,
            "sd3": StableDiffusion3Pipeline,
            "cog": CogVideoXPipeline,
            "ltx": LTXPipeline
        }
        return mapping.get(arch)

    def _truncate_prompt(self, prompt: str, max_length: int = 77) -> str:
        """Safely truncates prompt to specified length using pipeline tokenizers."""
        if not self.pipe or not prompt: return prompt
        
        # Check for multiple tokenizers (SDXL) or single (SD/Flux/etc)
        tokenizer = getattr(self.pipe, "tokenizer", None)
        if not tokenizer: return prompt
        
        try:
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            if len(tokens) > max_length:
                log.warning(f"[Engine] Prompt too long ({len(tokens)} tokens), truncating to {max_length} to avoid indexing errors.")
                return tokenizer.decode(tokens[:max_length], skip_special_tokens=True)
        except Exception as e:
            log.warning(f"[Engine] Truncation failed: {e}")
        return prompt

    def _load_model_pipeline(self, model_name: str, defer_gpu_move: bool = False, enable_h100_optimizations: bool = False):
        """Unified loader for all architectures and modalities."""
        gc.collect()
        torch.cuda.empty_cache()
        
        # Ultra-Modernization: Enable TF32 and FlashAttention
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.set_float32_matmul_precision("high")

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

        # Phase 10 & 11: Hardware Optimizations with Channels Last
        if self.current_modality != "video":
             self.pipe.to(memory_format=torch.channels_last)

        if arch == "sdxl":
             self.pipe.enable_freeu(**FREEU_CONFIG)
             # PAG/SAG are deprecated or moved in 0.37.1. 
             # To enable PAG, use StableDiffusionXLPAGPipeline or AutoPipeline.from_pipe(pipe, enable_pag=True)
             # self.pipe.enable_pag() 
             # self.pipe.enable_sag()
             if enable_h100_optimizations:
                  try:
                       from torchao.quantization import quantize_, Float8WeightOnlyConfig
                       log.info("[Engine] H100 Optimization: Starting UNet Quantization...")
                       quantize_(self.pipe.unet, Float8WeightOnlyConfig())
                       log.info("[Engine] H100 Optimization: Starting UNet Compilation (Reduce-Overhead)...")
                       self.pipe.unet = torch.compile(self.pipe.unet, mode="reduce-overhead", fullgraph=False)
                       log.info("[Engine] H100 Optimization: UNet Quantized + Compiled.")
                  except Exception as e:
                       log.warning(f"[Engine] Quantization/Compile failed: {e}")
        elif arch in ["flux", "cog", "ltx"] and enable_h100_optimizations:
             # Next-gen Transformer optimizations (FP8 and compile)
             try:
                  from torchao.quantization import quantize_, Float8WeightOnlyConfig
                  target_module = getattr(self.pipe, "transformer", None)
                  if target_module:
                       log.info(f"[Engine] H100 Optimization: Quantizing {arch} Transformer...")
                       quantize_(target_module, Float8WeightOnlyConfig())
                       log.info(f"[Engine] H100 Optimization: Compiling {arch} Transformer...")
                       setattr(self.pipe, "transformer", torch.compile(target_module, mode="reduce-overhead", fullgraph=False))
                       log.info(f"[Engine] H100 Optimization: {arch} Transformer Quantized + Compiled.")
             except Exception as e:
                  log.warning(f"[Engine] Optimization failed for {arch}: {e}")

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
                # Video Path (Phase 9 Dynamic)
                output = self.pipe(
                    prompt=heuristics["prompt"],
                    negative_prompt=heuristics["negative_prompt"],
                    num_frames=kwargs.get("num_frames", sampler_preset.get("num_frames", 24)),
                    num_inference_steps=kwargs.get("steps", heuristics["steps"]),
                    guidance_scale=kwargs.get("cfg", heuristics["cfg"]),
                    width=kwargs.get("width", 720),
                    height=kwargs.get("height", 480),
                )
                return output.frames
            else:
                # Image Path (Phase 9 Dynamic)
                # If guidance_distilled, we usually use cfg=1.0, which should be returned by heuristics["cfg"]
                effective_cfg = kwargs.get("cfg", heuristics["cfg"])
                effective_steps = kwargs.get("steps", heuristics["steps"])
                
                # Truncate prompts to avoid indexing errors with long quality boosters
                final_prompt = self._truncate_prompt(heuristics["prompt"])
                final_neg = self._truncate_prompt(heuristics["negative_prompt"])
                
                output = self.pipe(
                    prompt=final_prompt,
                    negative_prompt=final_neg if (self.current_arch != "flux" and not guidance_distilled) else None,
                    num_inference_steps=effective_steps,
                    guidance_scale=effective_cfg,
                    width=kwargs.get("width", 1024),
                    height=kwargs.get("height", 1024),
                    **{k: v for k, v in kwargs.items() if k in ["pag_scale", "sag_scale"]}
                )
                
                img_byte_arr = io.BytesIO()
                output.images[0].save(img_byte_arr, format='PNG')
                return img_byte_arr.getvalue()
