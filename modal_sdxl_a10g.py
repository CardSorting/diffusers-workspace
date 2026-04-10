import modal
import os
import time
import uuid
import sys
from fastapi import FastAPI, Response, HTTPException
from fastapi.responses import HTMLResponse

# Import common logic
from common import engine, models, config

# Configuration and Image Build
image = engine.build_image()

app = modal.App("sdxl-multi-model-a10g")

# Storage
model_volume = modal.Volume.from_name("sdxl-model-volume", create_if_missing=True)
model_nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol", create_if_missing=True)

# Job State Management
jobs = modal.Dict.from_name("a10g-jobs", create_if_missing=True)

@app.function(
    image=image,
    network_file_systems={"/mnt/nfs": model_nfs},
    volumes={"/mnt/vol": model_volume},
    timeout=1800 
)
def migrate_model_file(filename: str):
    """Background task to migrate a single model from NFS to Volume."""
    import shutil
    import time
    
    src = f"/mnt/nfs/{filename}"
    dst = f"/mnt/vol/{filename}"
    lock_file = f"/mnt/nfs/{filename}.lock"
    
    if os.path.exists(lock_file):
        try:
            with open(lock_file, "r") as f:
                lock_time = float(f.read().strip())
            if time.time() - lock_time < config.LOCK_TIMEOUT:
                return
        except Exception:
            pass
    
    try:
        with open(lock_file, "w") as f:
            f.write(str(time.time()))
    except Exception:
        return
    
    try:
        if not os.path.exists(src): return
        if os.path.exists(dst): return
        
        shutil.copy2(src, dst)
        model_volume.commit()
    finally:
        try:
            if os.path.exists(lock_file): os.remove(lock_file)
        except Exception: pass

@app.cls(
    gpu="A10G",
    image=image,
    volumes={"/mnt/vol": model_volume},
    network_file_systems={"/mnt/nfs": model_nfs},
    timeout=600,
    scaledown_window=300, 
    enable_memory_snapshot=True
)
class Model:
    @modal.enter()
    def setup_engine(self):
        """Initialize the SDXL engine and pre-load default model."""
        import torch
        # Ultra-Modernization: Enable TF32 and SDPA
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        
        # Phase 11: OmniEngine Initialization (ALTERNATE SPEED PATH)
        from common.logger import log
        log.info("[A10G] Initializing OmniEngine (ALTERNATE SPEED PATH - No torch.compile)...")
        self.engine = engine.OmniEngine(model_volume=model_volume, semaphore_limit=1, h100_optimizations=True)
        self.engine._load_model_pipeline(config.DEFAULT_MODEL, defer_gpu_move=True)
        
        # Expanded Warmup Cycle: Multi-Aspect Ratio (AOT Optimized)
        # log.info("[A10G] Starting ALTERNATE SPEED Warmup Cycle...")
        # total_start = time.time()
        # warmup_configs = [
        #     (1024, 1024), # 1:1
        #     (1344, 768),  # 16:9
        #     (768, 1344)   # 9:16
        # ]
        # for w, h in warmup_configs:
        #     try:
        #         log.info(f"[A10G] Warming up {w}x{h}...")
        #         w_start = time.time()
        #         self.engine.generate(prompt="warmup", steps=1, width=w, height=h)
        #         log.info(f"[A10G] Warmup for {w}x{h} took {time.time() - w_start:.2f}s")
        #     except Exception as e:
        #         log.warning(f"[A10G] Warmup failed for {w}x{h}: {e}")
        
        # log.info(f"[A10G] Warmup Cycle Complete. Total time: {time.time() - total_start:.2f}s")
        engine.log_resource_usage("Container-Startup")

    @modal.method()
    def run_inference(self, job_id: str, input_data: models.InferenceParams, seed: int = None, webhook_url: str = None):
        """Background inference task."""
        print(f"[Worker] Processing job {job_id}")
        
        try:
            job_data = jobs.get(job_id)
            if job_data:
                job_data["status"] = "generating"
                job_data["updated_at"] = time.time()
                jobs[job_id] = job_data
        except Exception: pass

        try:
            image_bytes = self.engine.generate(
                prompt=input_data.prompt, 
                model_name=input_data.model, 
                negative_prompt=input_data.negative_prompt,
                steps=input_data.steps, 
                cfg=input_data.cfg, 
                scheduler=input_data.scheduler, 
                width=input_data.width, 
                height=input_data.height,
                pag_scale=input_data.pag_scale,
                sag_scale=input_data.sag_scale,
                migrate_callback=migrate_model_file.spawn
            )
            
            output_path = f"{job_id}.png" 
            with open(f"/mnt/vol/{output_path}", "wb") as f:
                f.write(image_bytes)
            model_volume.commit()
            
            job_data = jobs.get(job_id)
            if job_data:
                job_data["status"] = "completed"
                job_data["updated_at"] = time.time()
                jobs[job_id] = job_data
                
            if webhook_url:
                import requests
                try: requests.post(webhook_url, json={"job_id": job_id, "status": "completed"}, timeout=5)
                except Exception: pass
        
        except Exception as e:
            print(f"[Worker] Job {job_id} failed: {e}")
            import traceback
            traceback.print_exc()
            
            job_data = jobs.get(job_id)
            if job_data:
                job_data["status"] = "failed"
                job_data["error"] = str(e)
                job_data["updated_at"] = time.time()
                jobs[job_id] = job_data
            
            if webhook_url:
                import requests
                try: requests.post(webhook_url, json={"job_id": job_id, "status": "failed", "error": str(e)}, timeout=5)
                except Exception: pass
    
    @modal.asgi_app()
    def web(self):
        """Web App for A100 Async API."""
        web_app = FastAPI(title="Omni-Modal Multi-Model A10G", description="Unified Image + Video Async API [PHASE-7]")
        
        @web_app.get("/health")
        async def health(): return {"status": "healthy", "version": "3.5.0-ultra-p10"}
            
        @web_app.post("/generate", status_code=202)
        async def generate_job(input_data: models.JobInput):
            job_id = str(uuid.uuid4())
            now = time.time()
            jobs[job_id] = {"job_id": job_id, "status": "queued", "created_at": now, "updated_at": now}
            
            self.run_inference.spawn(
                job_id=job_id,
                input_data=input_data,
                seed=input_data.seed,
                webhook_url=input_data.webhook_url
            )
            return {"job_id": job_id, "status": "queued"}
            
        @web_app.get("/result/{job_id}")
        async def job_status(job_id: str):
            job = jobs.get(job_id)
            if not job: raise HTTPException(status_code=404, detail="Job not found")
            if job["status"] == "completed":
                try:
                    model_volume.reload()
                    output_path = f"/mnt/vol/{job_id}.png"
                    if os.path.exists(output_path):
                        with open(output_path, "rb") as f:
                            return Response(content=f.read(), media_type="image/png")
                    return {"job_id": job_id, "status": "failed", "error": "file_lost"}
                except Exception: raise HTTPException(status_code=500)
            return job
            
        return web_app

# Version: 1.1.0-ultra
@app.local_entrypoint()
def sync():
    """Sync local models to Volume."""
    import subprocess
    remote_files = set([e.path for e in model_volume.listdir("/")])
    required_files = set(config.MODELS.values())
    missing = required_files - remote_files
    
    for filename in missing:
        if os.path.exists(filename):
            subprocess.run(["modal", "volume", "put", "sdxl-model-volume", filename], check=True)
