import requests
import time
import os

BASE_URL = "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run"
OUTPUT_DIR = "tests_v0.5/ultimate_audit_test"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Stress-test prompts to verify zero-frying with PAG and Disabled FreeU
ULTIMATE_PROMPTS = [
    "A majestic character with radiant glowing hair, intricate silver jewelry, cinematic golden hour lighting, masterpiece, best quality, newest, year 2026",
    "Cyberpunk street samurai at night, neon reflections in the rain, volumetric laser lighting, complex armor detail, masterpiece, best quality, newest, year 2026",
    "Ethereal angel with wings made of nebula and stars, cosmic background, vibrant crystalline textures, masterpiece, best quality, newest, year 2026",
    "Detailed character design sheet of a futuristic explorer, high-tech gadgets, mechanical backpack, clean white background, masterpiece, best quality, newest, year 2026"
]

def submit_job(prompt, index):
    print(f"Submitting ultimate hardening job {index+1}/4: {prompt[:50]}...")
    resp = requests.post(f"{BASE_URL}/generate", json={
        "prompt": prompt,
        "model": "chenkin-noob-xl"
    })
    resp.raise_for_status()
    return resp.json()["job_id"]

def poll_and_download(job_id, filename):
    print(f"Polling job {job_id}...")
    start_time = time.time()
    while time.time() - start_time < 1200: # 20 min timeout for hardening checks
        r = requests.get(f"{BASE_URL}/result/{job_id}")
        if r.headers.get("content-type") == "image/png":
            with open(filename, "wb") as f:
                f.write(r.content)
            print(f"Successfully saved to {filename}")
            return True
        elif r.json().get("status") == "failed":
            print(f"Job {job_id} failed: {r.json().get('error')}")
            return False
        time.sleep(10)
    print(f"Timeout for job {job_id}")
    return False

def main():
    job_ids = []
    for i, prompt in enumerate(ULTIMATE_PROMPTS):
        job_id = submit_job(prompt, i)
        job_ids.append((job_id, os.path.join(OUTPUT_DIR, f"hardened_sample_{i+1}.png")))
        time.sleep(1) 

    print("\nAll ultimate jobs submitted. Starting collection...")
    for job_id, filename in job_ids:
        poll_and_download(job_id, filename)

if __name__ == "__main__":
    main()
