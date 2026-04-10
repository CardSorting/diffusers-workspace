import modal
import os
import time
import uuid
from fastapi import FastAPI, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

# Import common logic
from common import engine, models, config
from common.logger import log

# Configuration and Image Build
image = engine.build_image()

app = modal.App("sdxl-multi-model-h100")

# Storage
model_volume = modal.Volume.from_name("sdxl-model-volume", create_if_missing=True)
model_nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol", create_if_missing=True)
jobs = modal.Dict.from_name("sdxl-jobs", create_if_missing=True)

@app.function(image=image, network_file_systems={"/mnt/nfs": model_nfs}, volumes={"/mnt/vol": model_volume}, timeout=1800)
def migrate_model_file(filename: str):
    import shutil
    import time
    src, dst, lock = f"/mnt/nfs/{filename}", f"/mnt/vol/{filename}", f"/mnt/nfs/{filename}.lock"
    if os.path.exists(lock):
        try:
            with open(lock, "r") as f:
                if time.time() - float(f.read().strip()) < config.LOCK_TIMEOUT: return
        except Exception: pass
    try:
        with open(lock, "w") as f: f.write(str(time.time()))
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            model_volume.commit()
    finally:
        if os.path.exists(lock): os.remove(lock)

@app.cls(
    gpu="H100",
    image=image,
    network_file_systems={"/mnt/nfs": model_nfs},
    volumes={"/mnt/vol": model_volume},
    scaledown_window=300,
    startup_timeout=1200,
)
class Model:
    @modal.enter()
    def setup(self):
        # Phase 11: OmniEngine Initialization (STABLE OPTIMIZED)
        self.engine = engine.OmniEngine(model_volume, semaphore_limit=4, h100_optimizations=True)
        self.engine._load_model_pipeline(config.DEFAULT_MODEL, defer_gpu_move=True)
        
        # Expanded Warmup Cycle: ALTERNATE SPEED PATH (SDPA Optimized)
        # log.info("[H100] Starting ALTERNATE SPEED Warmup Cycle...")
        # log.info("[H100] NOTE: This uses high-performance SDPA backends (No torch.compile).")
        # total_start = time.time()
        # warmup_configs = [
        #     (1024, 1024), # 1:1
        #     (1344, 768),  # 16:9
        #     (768, 1344)   # 9:16
        # ]
        # for w, h in warmup_configs:
        #     try:
        #         engine.log_resource_usage(f"Warmup-{w}x{h}-Start")
        #         log.info(f"[H100] Warming up {w}x{h}...")
        #         w_start = time.time()
        #         self.engine.generate(prompt="warmup", steps=1, width=w, height=h)
        #         log.info(f"[H100] Warmup for {w}x{h} took {time.time() - w_start:.2f}s")
        #         engine.log_resource_usage(f"Warmup-{w}x{h}-End")
        #     except Exception as e:
        #         log.warning(f"[H100] Warmup failed for {w}x{h}: {e}")
        # log.info(f"[H100] Warmup Cycle Complete. Total time: {time.time() - total_start:.2f}s")

    @modal.method()
    def process_job(self, job_id: str, input_data: models.JobInput, **kwargs):
        import time
        jobs[job_id] = {"status": "generating", "updated_at": time.time(), "job_id": job_id}
        try:
            image_bytes = self.engine.generate(
                prompt=input_data.prompt, model_name=input_data.model, 
                negative_prompt=input_data.negative_prompt, steps=input_data.steps, 
                cfg=input_data.cfg, scheduler=input_data.scheduler, 
                width=input_data.width or 1024, height=input_data.height or 1024,
                pag_scale=input_data.pag_scale,
                sag_scale=input_data.sag_scale,
                migrate_callback=migrate_model_file.spawn
            )
            with open(f"/mnt/vol/{job_id}.png", "wb") as f: f.write(image_bytes)
            model_volume.commit()
            jobs[job_id] = {"status": "completed", "updated_at": time.time(), "job_id": job_id}
            return image_bytes
        except Exception as e:
            jobs[job_id] = {"status": "failed", "error": str(e), "updated_at": time.time(), "job_id": job_id}

    @modal.asgi_app()
    def web(self):
        web_app = FastAPI(title="Omni-Modal Multi-Model H100", description="Unified Image + Video Async API [PHASE-10-ULTRA]")
        web_app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

        @web_app.get("/ping")
        async def ping(): return "pong"

        @web_app.get("/", response_class=HTMLResponse)
        async def status_page():
            return f"<html><body><h1>SDXL H100 Service</h1><p>Status: Online</p></body></html>"

        @web_app.post("/generate")
        async def generate_async(item: models.JobInput):
            job_id = str(uuid.uuid4())
            jobs[job_id] = {"status": "queued", "updated_at": time.time(), "job_id": job_id}
            self.process_job.spawn(job_id, item)
            return models.JobSubmitResponse(job_id=job_id, status="queued")

        @web_app.get("/result/{job_id}")
        @web_app.get("/jobs/{job_id}")
        async def get_job_result(job_id: str):
            job_data = jobs.get(job_id)
            if not job_data: raise HTTPException(status_code=404)
            if job_data["status"] == "completed":
                try:
                    try:
                        model_volume.reload()
                    except RuntimeError: pass
                    with open(f"/mnt/vol/{job_id}.png", "rb") as f:
                        return Response(content=f.read(), media_type="image/png")
                except FileNotFoundError: return JSONResponse(content=job_data)
            return JSONResponse(content=job_data)
            
        return web_app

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
