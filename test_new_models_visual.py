import requests
import time
import os

BASE_URL = "https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run"

MODELS = ["crystal-cuteness", "veretoon-v10"]
PROMPTS = [
    "A majestic white dragon on top of a mountain, high quality, masterpiece",
    "A cybernetic forest with glowing plants, synthwave aesthetic, detailed",
    "A cute anime girl in a futuristic pilot outfit, vibrant colors",
    "A mystical landscape with floating islands and waterfalls at sunset"
]

def submit_job(model, prompt):
    print(f"Submitting job for {model}: '{prompt[:30]}...'")
    resp = requests.post(f"{BASE_URL}/generate", json={
        "prompt": prompt,
        "model": model,
        "steps": 30,
        "width": 1024,
        "height": 1024
    })
    resp.raise_for_status()
    return resp.json()["job_id"]

def poll_and_download(job_id, output_path):
    print(f"Polling job {job_id}...")
    start_time = time.time()
    while time.time() - start_time < 600: # 10 min timeout
        r = requests.get(f"{BASE_URL}/result/{job_id}")
        if r.headers.get("content-type") == "image/png":
            with open(output_path, "wb") as f:
                f.write(r.content)
            print(f"Saved to {output_path}")
            return True
        elif r.json().get("status") == "failed":
            print(f"Job {job_id} failed: {r.json().get('error')}")
            return False
        time.sleep(5)
    print(f"Timeout for job {job_id}")
    return False

def main():
    jobs = []
    # Submit all
    for model in MODELS:
        for i, prompt in enumerate(PROMPTS):
            job_id = submit_job(model, prompt)
            jobs.append((job_id, f"{model.replace('-', '_')}_{i+1}.png"))
            time.sleep(1) # Small delay between submissions

    # Poll all
    for job_id, output_path in jobs:
        poll_and_download(job_id, output_path)

if __name__ == "__main__":
    main()
