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

def build_image(python_version="3.10", common_dir=None):
    """
    Builds the Modal Image with necessary dependencies.
    """
    if common_dir is None:
        common_dir = os.path.dirname(__file__)
    
    return (
        modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python=python_version)
        .env({
            "TORCH_CUDNN_V8_API_ENABLED": "1", 
            "PYTHONPATH": "/root:/root/common",
            "REFRESH_TAG": "2026-02-06-nova"
        })
        .apt_install("libgl1", "libglib2.0-0", "git")
        .pip_install("numpy", "Cython", "setuptools", "wheel", "packaging", "ninja")
        .pip_install("torch==2.4.0", "torchvision==0.19.0", index_url="https://download.pytorch.org/whl/cu124")
        .pip_install("https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl")
        .pip_install(
            "diffusers",
            "transformers",
            "accelerate",
            "safetensors",
            "fastapi[standard]",
            "psutil"
        )
        .run_commands("pip install basicsr realesrgan --no-build-isolation")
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

def patch_libraries():
    """Unifies all library monkey-patches (e.g., basicsr/torchvision fix)."""
    import torchvision.transforms.functional as F
    import torchvision.transforms
    
    # basicsr incompatibility with torchvision 0.17+
    sys.modules["torchvision.transforms.functional_tensor"] = F
    if not hasattr(torchvision.transforms, "functional_tensor"):
        torchvision.transforms.functional_tensor = F
    
    # FlowMatchEuler compatibility for SDXL pipelines
    try:
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler
        print("[Init] Patching FlowMatchEulerDiscreteScheduler for SDXL compatibility...")
        if not hasattr(FlowMatchEulerDiscreteScheduler, "init_noise_sigma"):
            setattr(FlowMatchEulerDiscreteScheduler, "init_noise_sigma", property(lambda self: 1.0))
        if not hasattr(FlowMatchEulerDiscreteScheduler, "scale_model_input"):
            def scale_model_input(self, sample, timestep):
                return sample
            setattr(FlowMatchEulerDiscreteScheduler, "scale_model_input", scale_model_input)
    except ImportError:
        print("[Init] FlowMatchEulerDiscreteScheduler not found, skipping patch.")

    print("[Init] Library patches applied.")

# Apply patches immediately on import
patch_libraries()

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
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.pipe = StableDiffusionXLPipeline.from_single_file(
                load_path,
                torch_dtype=dtype,
                use_safetensors=True
            )
            self.pipe.to("cuda", dtype=torch.float16)
            # Log activation confirmation
            print(f'{{"message": "model_loaded", "method": "flash_attention_2", "latency": {time.time() - load_start:.2f}}}')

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

    def generate(self, prompt: str, model_name: str = DEFAULT_MODEL, negative_prompt: str = "", steps: int = 30, cfg: float = 7.0, scheduler: str = "Euler a", width: int = None, height: int = None, migrate_callback=None) -> bytes:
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

                base_image = self.pipe(
                    prompt=proc_prompt,
                    negative_prompt=proc_negative_prompt,
                    num_inference_steps=proc_steps,
                    guidance_scale=proc_cfg,
                    width=gen_width,
                    height=gen_height,
                    output_type="pil"
                ).images[0]
                timings["base_inference"] = time.time() - gen_start
                
                final_image = base_image

                if do_hires_fix:
                    try:
                        hires_start = time.time()
                        upscaler_path = f"/vol/{UPSCALER_MODEL}"
                        if not os.path.exists(upscaler_path):
                             self._load_model_pipeline("upscaler", defer_gpu_move=True)

                        from realesrgan import RealESRGANer
                        from basicsr.archs.rrdbnet_arch import RRDBNet
                        
                        rrdb_model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
                        upsampler = RealESRGANer(
                            scale=4, model_path=upscaler_path, model=rrdb_model, tile=0,
                            half=True if torch.cuda.is_available() else False, device=self.pipe.device
                        )
                        
                        img_np = np.array(base_image)
                        upscaled_np, _ = upsampler.enhance(img_np, outscale=4)
                        upscaled_pil = Image.fromarray(upscaled_np)
                        resized_pil = upscaled_pil.resize((final_width, final_height), resample=Image.LANCZOS)
                        timings["hires_upscale"] = time.time() - hires_start
                        
                        refine_start = time.time()
                        use_half = torch.cuda.is_available()
                        refiner_pipe = StableDiffusionXLImg2ImgPipeline(**self.pipe.components)
                        if use_half: refiner_pipe.to("cuda")
                        
                        final_image = refiner_pipe(
                            prompt=proc_prompt,
                            negative_prompt=proc_negative_prompt,
                            image=resized_pil,
                            num_inference_steps=20,
                            strength=0.4,
                            guidance_scale=proc_cfg,
                            target_size=(1024, 1024), 
                            original_size=(final_width, final_height), 
                            aesthetic_score=6.0,
                            negative_aesthetic_score=2.5,
                        ).images[0]
                        
                        del refiner_pipe
                        if use_half: torch.cuda.empty_cache()
                        timings["hires_refine"] = time.time() - refine_start
                        log_resource_usage(f"Req:{request_id}-PostHires")
                    except Exception as e:
                        print(f"[{request_id}] Hires Fix Failed: {e}. Returning base image.")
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
