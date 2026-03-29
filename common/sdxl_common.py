import modal
import os
import io
import threading
import gc
import time
import uuid
import sys
from collections import OrderedDict
from typing import Optional, Literal

# Constants
LOCK_TIMEOUT = 1800  # 30 mins for migration lock
UPSCALER_MODEL = "RealESRGAN_x4plus_anime_6B.pth"
UPSCALER_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"

MODELS = {
    "nova-furry-xl": "novaFurryXL_ilV140.safetensors",
    "perfect-illustrious": "perfectrsbmixIllustrious_definitivelambda.safetensors",
    "gray-color": "graycolor_v17.safetensors",
    "scyrax-pastel": "scyraxPastelCore_v121.safetensors",
    "ani-detox": "aniDetox_sketchsmith.safetensors",
    "animij-v7": "animij_v7.safetensors",
    "swijtspot-no1": "swijtspot_no1.safetensors",
    "wai-illustrious": "waiIllustriousSDXL_v160.safetensors",
    "rin-anime-blend": "rinAnimeBlendArblend_v30.safetensors",
    "rin-anime-popcute": "rinAnimepopcute_v30.safetensors",
    "crystal-cuteness": "CrystalCuteness.safetensors",
    "veretoon-v10": "veretoon_v10.safetensors",
    "chenkin-noob-xl": "ChenkinNoob-XL-v0.2-Rectified-Flow.safetensors",
    "nova-3d-cg-xl": "nova3DCGXL_ilV80.safetensors"
}

DEFAULT_MODEL = "wai-illustrious"

def build_image(python_version="3.12", common_dir=None):
    """
    Builds the Modal Image with necessary dependencies.
    """
    if common_dir is None:
        common_dir = os.path.dirname(__file__)
    
    return (
        modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python=python_version)
        .env({
            "TORCH_CUDNN_V8_API_ENABLED": "1", 
            "PYTHONPATH": "/root:/root/common",
            "REFRESH_TAG": "2026-03-29-ultra"
        })
        .apt_install("libgl1", "libglib2.0-0", "git")
        .pip_install("numpy", "Cython", "setuptools", "wheel", "packaging", "ninja")
        .pip_install("torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124")
        .pip_install(
            "diffusers==0.34.0",
            "transformers==4.48.0",
            "accelerate==1.3.0",
            "safetensors",
            "fastapi[standard]",
            "psutil",
            "taesd",
            "torchao"
        )
        .add_local_dir(common_dir, remote_path="/root/common")
    )

def log_resource_usage(tag: str = ""):
    """Logs current RAM and VRAM usage."""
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
            
        print(f"[Telemetry] {tag} | RAM: {ram_usage} | VRAM: {vram_status}")
    except Exception as e:
        print(f"[Telemetry] Error logging resources: {e}")

# Removed legacy patches for basicsr/torchvision

class SDXLEngine:
    def __init__(self, model_volume, semaphore_limit: int = 1):
        """
        initializes the SDXL Engine.
        :param model_volume: The modal.Volume object used for reloading/integrity checks.
        :param semaphore_limit: Concurrency limit for inference (1 for A10G, higher for H100).
        """
        self.lock = threading.Semaphore(semaphore_limit) 
        self.current_model = None
        self.pipe = None
        self.loaded_models = OrderedDict() # Cache for models in CPU RAM (LRU)
        self.model_volume = model_volume
        self.taesd = None # Tiny VAE Cache

    def _verify_integrity(self, path: str, model_name: str) -> bool:
        """Checks if the file exists and has a reasonable size."""
        if not os.path.exists(path):
            return False
        try:
            size = os.path.getsize(path)
            # SDXL ~5GB, Upscaler ~17MB
            min_size = 100 * 1024 * 1024 if model_name != "upscaler" else 10 * 1024 * 1024
            if size < min_size:
                print(f"[Integrity] File {path} too small: {size} bytes.")
                return False
            return True
        except Exception as e:
            print(f"[Integrity] Error checking {path}: {e}")
            return False

    def _load_model_pipeline(self, model_name: str, defer_gpu_move: bool = False, enable_h100_optimizations: bool = False):
        """Internal helper to load a specific model pipeline."""
        from diffusers import StableDiffusionXLPipeline
        import torch
        import time
        import gc

        # Aggressive cleanup before loading
        gc.collect()
        torch.cuda.empty_cache()
        
        # Ultra-Modernization: Enable TF32 for Ampere/Hopper speedups
        print("[Modernization] Enabling TF32 Precision...")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        if model_name not in MODELS and model_name != "upscaler":
            raise ValueError(f"Model '{model_name}' not found. Available models: {list(MODELS.keys())}")

        filename = MODELS.get(model_name) or UPSCALER_MODEL
        vol_path = f"/vol/{filename}"
        nfs_path = f"/nfs/{filename}"
        
        # Determine load path
        load_path = None
        source_type = "UNKNOWN"
        
        # Check if migration is in progress with stale lock protection
        lock_path = f"/nfs/{filename}.lock"
        if os.path.exists(lock_path):
            try:
                with open(lock_path, "r") as f:
                    lock_time = float(f.read().strip())
                if time.time() - lock_time > LOCK_TIMEOUT:
                    print(f"[Load] Stale lock for {filename} ignored.")
                else:
                    print(f"[Load] Active migration lock detected for {filename}. Waiting up to 30s...")
                    wait_start = time.time()
                    while os.path.exists(lock_path) and time.time() - wait_start < 30:
                        time.sleep(2)
            except Exception:
                pass
        
        # Ensure we have the latest view of the Volume
        try:
            self.model_volume.reload()
        except Exception as e:
            print(f"[Volume] Warning: Could not reload model_volume: {e}")
        
        # Check Volume first (Fast Path)
        if self._verify_integrity(vol_path, model_name):
            load_path = vol_path
            source_type = "VOLUME"
        else:
            if os.path.exists(vol_path):
                print(f"[Recovery] Deleting corrupt volume file: {vol_path}")
                os.remove(vol_path)

        # Fallback to NFS or Download
        if load_path is None:
            if self._verify_integrity(nfs_path, model_name):
                print(f"Model NOT in Volume. Falling back to NFS: {nfs_path}")
                if not os.path.exists(lock_path):
                    # Migration spawn is handled by the caller (app function) usually, 
                    # but here we just note source type.
                    pass
                load_path = nfs_path
                source_type = "NFS"
            elif model_name == "upscaler":
                 print(f"Upscaler model not found. Downloading...")
                 import requests
                 try:
                     response = requests.get(UPSCALER_URL, stream=True)
                     response.raise_for_status()
                     with open(vol_path, 'wb') as f:
                         for chunk in response.iter_content(chunk_size=8192):
                             f.write(chunk)
                     print(f"Upscaler downloaded to {vol_path}")
                     load_path = vol_path
                     source_type = "DOWNLOAD"
                 except Exception as e:
                     raise RuntimeError(f"Failed to download upscaler: {e}")
            else:
                raise FileNotFoundError(f"Model {filename} not found in Volume OR NFS.")

        if model_name == "upscaler":
            return source_type

        start_time = time.time()

        if self.pipe is not None and self.current_model:
            print(f"Moving current model '{self.current_model}' to CPU cache...")
            self.pipe.to("cpu")
            self.loaded_models[self.current_model] = self.pipe
            self.pipe = None
            
        torch.cuda.empty_cache()
        gc.collect()

        if model_name in self.loaded_models:
             print(f"Restoring model '{model_name}' from CPU cache...")
             self.pipe = self.loaded_models.pop(model_name)
             self.pipe.to("cuda")
             self.current_model = model_name
             print(f"Model '{model_name}' restored from cache in {time.time() - start_time:.2f}s.")
             log_resource_usage("Post-Cache-Restore")
             return "CACHE"

        while len(self.loaded_models) > 1: 
            removed_name, removed_pipe = self.loaded_models.popitem(last=False)
            print(f"Evicting '{removed_name}' from CPU cache to free RAM...")
            del removed_pipe
            gc.collect()

        print(f"Loading model '{model_name}' from {source_type} ({load_path})...")
        try:
            load_start = time.time()
            # Determine optimal dtype for hardware
            dtype = torch.bfloat16 if enable_h100_optimizations else torch.float16
            
            self.pipe = StableDiffusionXLPipeline.from_single_file(
                load_path,
                torch_dtype=dtype,
                use_safetensors=True,
                mmap=True # Phase 4: Zero-copy weight loading from Volume
            )
            self.pipe.to("cuda", dtype=dtype)
            
            # Phase 4 Modernization: torchao FP8 for H100
            if enable_h100_optimizations:
                 try:
                     from torchao.quantization import quantize_, float8_weight_only
                     print("[Modernization] Applying torchao native FP8 (Hopper) quantization...")
                     quantize_(self.pipe.unet, float8_weight_only())
                 except Exception as e:
                     print(f"[Modernization] Warning: torchao quantization failed: {e}")
            
            # Load TAESD for fast previews/hires-fix base
            if self.taesd is None:
                try:
                    from taesd import TAESD
                    print("[Modernization] Loading TinyVAE (TAESD)...")
                    self.taesd = TAESD.from_pretrained("madebyollin/taesd-xl", torch_dtype=dtype).to("cuda")
                except Exception as e:
                    print(f"Warning: Could not load TAESD: {e}")
            
            # Phase 2 & 3 Modernization: Explicit SDPA, FreeU, and PAG
            print("[Modernization] Enabling FreeU v2, SDPA, and PAG...")
            self.pipe.enable_freeu(s1=0.6, s2=0.4, b1=1.1, b2=1.2)
            self.pipe.enable_pag()
            
            # Phase 2 & 4 Modernization: torch.compile
            if enable_h100_optimizations:
                 print("[Modernization] Applying torch.compile (max-autotune) to UNet/Hopper...")
                 try:
                     # Phase 4: Upgrade to max-autotune for Hopper-class speedups
                     self.pipe.unet = torch.compile(self.pipe.unet, mode="max-autotune", fullgraph=True)
                 except Exception as e:
                     print(f"[Modernization] Warning: UNet compilation failed: {e}")

            # Log activation confirmation
            print(f'{{"message": "model_loaded", "method": "sdpa", "latency": {time.time() - load_start:.2f}}}')

            # Optimizations
            try:
                import torch
                
                # Channels Last allows for better memory layout on Tensor Cores
                self.pipe.unet.to(memory_format=torch.channels_last)
                self.pipe.vae.to(memory_format=torch.channels_last)

                if enable_h100_optimizations:
                    print("[Optimization] Applying H100 optimizations...")
                    # H100 specific: disable slicing/tiling for throughput since we have memory
                    self.pipe.vae.disable_slicing()
                    self.pipe.vae.disable_tiling()
                    
                    # Compilation (Optional - often adds warmup overhead)
                    # print("[Optimization] Compiling models with torch.compile...")
                    # self.pipe.unet = torch.compile(self.pipe.unet, mode="reduce-overhead", fullgraph=True)
                else:
                    print("[Optimization] Applying A10G/Standard optimizations...")
                    # A10G specific: enable slicing/tiling for memory safety
                    self.pipe.vae.enable_slicing()
                    self.pipe.vae.enable_tiling()
                
            except Exception as e:
                 import traceback
                 traceback.print_exc()
                 print(f"[Optimization] Warning: Optimization failed: {e}")

            self.current_model = model_name
            device_status = "CPU (Deferred)" if defer_gpu_move else "GPU"
            print(f"Model '{model_name}' loaded successfully in {time.time() - load_start:.2f}s. Device: {device_status}")
            log_resource_usage("Post-Model-Load")
            return source_type
        except Exception as e:
            print(f"Critical error loading model '{model_name}': {e}")
            if source_type == "VOLUME":
                print(f"[Recovery] Deleting potentially corrupt file {vol_path}")
                try:
                    os.remove(vol_path)
                except Exception:
                    pass
            self.current_model = None
            raise e

            self.current_model = None
            raise e

    def generate(self, prompt: str, model_name: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a", width: int = None, height: int = None, pag_scale: float = 3.0, migrate_callback=None) -> bytes:
        """Run inference core logic. migrate_callback is a function to spawn migration if needed."""
        from diffusers import EulerAncestralDiscreteScheduler, DPMSolverMultistepScheduler, StableDiffusionXLImg2ImgPipeline
        import torch
        from . import nova_utils
        import time
        import io
        import numpy as np
        from PIL import Image

        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        timings = {}

        target_width = width or 1024
        target_height = height or 1024

        model_config = nova_utils.get_model_config(model_name, prompt, negative_prompt)
        proc_prompt = model_config.get("prompt", prompt)
        proc_negative_prompt = model_config.get("negative_prompt", negative_prompt)
        do_hires_fix = model_config.get("hires_fix", False)
        
        # Use model config for defaults if user didn't explicitly override common defaults
        proc_steps = steps if steps != 30 else model_config.get("steps", steps)
        proc_cfg = cfg if cfg != 7.0 else model_config.get("cfg", cfg)
        proc_scheduler = scheduler if scheduler != "Euler a" else model_config.get("scheduler", scheduler)
        
        target_width = width or model_config.get("width", 1024)
        target_height = height or model_config.get("height", 1024)
        
        print(f"[{request_id}] Inference Start | Model: {model_name} | Hires: {do_hires_fix}")

        # Acquisition with timeout
        acquired = self.lock.acquire(timeout=60)
        if not acquired:
            raise RuntimeError(f"[{request_id}] Could not acquire inference lock after 60s")
        
        try:
            # Defensive: Clear cache before starting anything
            gc.collect()
            torch.cuda.empty_cache()
            
            # Model management
            mgmt_start = time.time()
            if self.pipe is not None and self.pipe.device.type == "cpu":
                self.pipe.to("cuda")

            if self.current_model != model_name or self.pipe is None:
                source_type = self._load_model_pipeline(model_name)
                # Trigger migration if we loaded from NFS (only in generate(), not during setup_engine)
                if source_type == "NFS" and migrate_callback:
                    filename = MODELS.get(model_name)
                    if filename:
                        # lock_path check removed to let the migrate_callback/migrate_model_file handle concurrency
                        print(f"[{request_id}] Triggering background migration for {filename}...")
                        try:
                            migrate_callback(filename)
                        except Exception as e:
                            print(f"[Migration] Warning: Could not spawn background migration: {e}")
            
            if proc_scheduler == "Euler a":
                self.pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipe.scheduler.config)
            elif proc_scheduler == "DPM++ 2M Karras":
                self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config, use_karras_sigmas=True)
            elif proc_scheduler == "FlowMatchEuler":
                from diffusers import FlowMatchEulerDiscreteScheduler
                # Shift 3.0 is recommended for this model
                self.pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(self.pipe.scheduler.config, shift=3.0)
                
            timings["model_mgmt"] = time.time() - mgmt_start

            timings["model_mgmt"] = time.time() - mgmt_start

            with torch.inference_mode():
                # Base Generation
                gen_start = time.time()
                gen_width, gen_height = target_width, target_height
                if do_hires_fix:
                    final_width = (int(target_width * 1.5) // 8) * 8
                    final_height = (int(target_height * 1.5) // 8) * 8
                    print(f"[{request_id}] Hires Resize: {gen_width}x{gen_height} -> {final_width}x{final_height}")

                # Use TAESD for base image if we are doing hires-fix to save decoding time
                original_vae = self.pipe.vae
                if do_hires_fix and self.taesd is not None:
                    self.pipe.vae = self.taesd

                base_image = self.pipe(
                    prompt=proc_prompt,
                    negative_prompt=proc_negative_prompt,
                    num_inference_steps=proc_steps,
                    guidance_scale=proc_cfg,
                    pag_scale=pag_scale,
                    width=gen_width,
                    height=gen_height,
                    output_type="pil"
                ).images[0]
                
                # Restore full VAE
                if do_hires_fix and self.taesd is not None:
                    self.pipe.vae = original_vae
                timings["base_inference"] = time.time() - gen_start
                
                final_image = base_image

                if do_hires_fix:
                    try:
                        hires_start = time.time()
                        # Native Hires-Fix: Bi-cubic upscale followed by Image-to-Image refinement
                        final_width = (int(target_width * 1.5) // 8) * 8
                        final_height = (int(target_height * 1.5) // 8) * 8
                        
                        print(f"[{request_id}] Native Hires-Fix: {target_width}x{target_height} -> {final_width}x{final_height}")
                        
                        # High-quality resize
                        resized_pil = base_image.resize((final_width, final_height), resample=Image.LANCZOS)
                        timings["hires_upscale"] = time.time() - hires_start
                        
                        refine_start = time.time()
                        from diffusers import StableDiffusionXLImg2ImgPipeline
                        
                        # Reuse components for the refiner pass to save VRAM and load time
                        refiner_pipe = StableDiffusionXLImg2ImgPipeline(**self.pipe.components)
                        # Phase 3 Modernization: Enable PAG on refiner
                        refiner_pipe.enable_pag()
                        
                        # Run refinement at low strength to add detail without changing content
                        final_image = refiner_pipe(
                            prompt=proc_prompt,
                            negative_prompt=proc_negative_prompt,
                            image=resized_pil,
                            num_inference_steps=20, # Reduced steps for speed
                            strength=0.35, # Optimal for detail preservation
                            guidance_scale=proc_cfg,
                            pag_scale=pag_scale,
                            target_size=(target_width, target_height), 
                            original_size=(final_width, final_height),
                        ).images[0]
                        
                        del refiner_pipe
                        torch.cuda.empty_cache()
                        timings["hires_refine"] = time.time() - refine_start
                        log_resource_usage(f"Req:{request_id}-PostHires")
                    except Exception as e:
                        print(f"[{request_id}] Native Hires Fix Failed: {e}. Returning base image.")
                        import traceback
                        traceback.print_exc()

            byte_stream = io.BytesIO()
            final_image.save(byte_stream, format="PNG")
            
            total_duration = time.time() - start_time
            print(f"[{request_id}] Inference Success | Total: {total_duration:.2f}s | {timings}")
            return byte_stream.getvalue()
        finally:
            # Defensive: Clear cache after generation
            gc.collect()
            torch.cuda.empty_cache()
            self.lock.release()
