import modal
import os
import uuid
import time
import sys
from common import models, config

# Config for Test Script
# IMPORTANT: Ensure the app is deployed with: modal deploy modal_sdxl_h100.py
APP_NAME = "sdxl-multi-model-h100"
OUTPUT_DIR = "h100_optimization_results"
MODEL_NAME = config.DEFAULT_MODEL

# Ensure output directory exists
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"[*] Created output directory: {OUTPUT_DIR}")

def run_test():
    print(f"--- Starting H100 Optimization Verification ---")
    
    try:
        # Connect to the H100 class
        H100 = modal.Cls.from_name(APP_NAME, "OmniInferenceH100")
        h100_instance = H100()
        print(f"[*] Successfully connected to Modal app: {APP_NAME}")
    except Exception as e:
        print(f"[-] Error: Could not find H100 app '{APP_NAME}'.")
        print("    Please deploy the app first: modal deploy modal_sdxl_h100.py")
        sys.exit(1)

    # Define test configurations with NEW CREATIVE PROMPTS (Phase 11: Alternate Speed Path)
    test_configs = [
        {
            "desc": "Square (1:1) - Cyberpunk Anime", 
            "w": 1024, "h": 1024,
            "prompt": "An ethereal cyberpunk fox spirit in a Tokyo alleyway, glowing blue flames, intricate traditional kimono with circuit patterns, soft volumetric lighting, masterpiece, high quality anime style"
        },
        {
            "desc": "Landscape (16:9) - Sci-Fi Vista", 
            "w": 1344, "h": 768,
            "prompt": "Breathtaking landscape of a floating crystal forest on a distant ringed planet, multiple moons in the sky, shimmering waterfall made of liquid light, hyper-detailed, cinematic wide shot"
        },
        {
            "desc": "Portrait (9:16) - Gothic Fantasy", 
            "w": 768, "h": 1344,
            "prompt": "Dark gothic queen standing in a rain-slicked cathedral, silver armor adorned with black roses, raven wings behind her, dramatic lighting from the stained glass, intricate textures, masterpiece, portrait shot"
        }
    ]

    for cfg in test_configs:
        width, height = cfg["w"], cfg["h"]
        job_id = str(uuid.uuid4())
        filename = f"{OUTPUT_DIR}/h100_alternate_{width}x{height}_{job_id[:8]}.png"
        
        print(f"\n[*] Testing {cfg['desc']} ({width}x{height})...")
        start_time = time.time()
        
        try:
            print("    Requesting generation (Alternate Speed Path - SDPA Optimized)...")
            image_bytes = h100_instance.process_job.remote(
                job_id=job_id,
                input_data=models.JobInput(
                    prompt=cfg["prompt"],
                    model=MODEL_NAME,
                    steps=30, # Standard steps for quality verification
                    width=width,
                    height=height
                )
            )
            
            # Since we modified modal_sdxl_h100.py to return bytes, we can save directly
            if image_bytes and isinstance(image_bytes, bytes):
                with open(filename, "wb") as f:
                    f.write(image_bytes)
                duration = time.time() - start_time
                print(f"[+] SUCCESS: Image saved to {filename}")
                print(f"    Elapsed time: {duration:.2f}s")
            else:
                print(f"[-] ERROR: Received invalid response type or None.")
            
        except Exception as e:
            print(f"[-] ERROR: Failed to generate {cfg['desc']}: {e}")

    print(f"\n--- H100 Verification Complete ---")
    print(f"Results are available in: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    run_test()
