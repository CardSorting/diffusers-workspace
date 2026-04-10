import requests
import time
import os

BASE_URL = "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run"
OUTPUT_DIR = "tests_v0.5/rollback_verification"
os.makedirs(OUTPUT_DIR, exist_ok=True)

VERIFICATION_PROMPTS = [
    "A stunning portrait of a space explorer girl, highly detailed, expressive eyes, artistic lighting, masterpiece, best quality, newest, year 2026",
    "A majestic character with radiant glowing hair, intricate jewelry, masterpiece, best quality, newest, year 2026"
]

def submit_job(prompt, index):
    print(f"Submitting rollback job {index+1}/2: {prompt[:50]}...")
    # Using baseline server-side defaults (Euler a, CFG 5.5, 28 steps)
    resp = requests.post(f"{BASE_URL}/generate", json={
        "prompt": prompt,
        "model": "chenkin-noob-xl"
    })
    resp.raise_for_status()
    return resp.json()["job_id"]

def poll_and_download(job_id, filename):
    print(f"Polling job {job_id}...")
    start_time = time.time()
    while time.time() - start_time < 900:
        r = requests.get(f"{BASE_URL}/result/{job_id}")
        if r.headers.get("content-type") == "image/png":
            with open(filename, "wb") as f:
                f.write(r.content)
            print(f"Successfully saved to {filename}")
            return True
        elif r.json().get("status") == "failed":
            print(f"Job {job_id} failed: {r.json().get('error')}")
            return False
        time.sleep(5)
    return False

def main():
    job_ids = []
    for i, prompt in enumerate(VERIFICATION_PROMPTS):
        job_id = submit_job(prompt, i)
        job_ids.append((job_id, os.path.join(OUTPUT_DIR, f"verification_{i+1}.png")))
        time.sleep(1) 

    for job_id, filename in job_ids:
        poll_and_download(job_id, filename)

if __name__ == "__main__":
    main()
