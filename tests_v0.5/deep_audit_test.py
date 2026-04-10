import requests
import time
import os

BASE_URL = "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run"
OUTPUT_DIR = "tests_v0.5/deep_audit_test"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# High-contrast prompts to test for "frying" (oversaturation)
AUDIT_PROMPTS = [
    "A vibrant character in a neon-drenched cyberpunk city, rain-slicked streets, intense volumetric fog, masterpiece, best quality, newest, year 2026",
    "A stunning portrait of a fire mage girl, flames swirling around her, glowing amber eyes, dark background, cinematic lighting, masterpiece, best quality, newest, year 2026",
    "A high-fidelity character design sheet, multiple views, intricate tactical armor, carbon fiber textures, masterpiece, best quality, newest, year 2026",
    "Celestial goddess in the center of a supernova, crystalline architecture, blinding light, ethereal wings, masterpiece, best quality, newest, year 2026"
]

def submit_job(prompt, index):
    print(f"Submitting audit job {index+1}/4: {prompt[:50]}...")
    resp = requests.post(f"{BASE_URL}/generate", json={
        "prompt": prompt,
        "model": "chenkin-noob-xl"
    })
    resp.raise_for_status()
    return resp.json()["job_id"]

def poll_and_download(job_id, filename):
    print(f"Polling job {job_id}...")
    start_time = time.time()
    while time.time() - start_time < 900: # 15 min timeout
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
    print(f"Timeout for job {job_id}")
    return False

def main():
    job_ids = []
    for i, prompt in enumerate(AUDIT_PROMPTS):
        job_id = submit_job(prompt, i)
        job_ids.append((job_id, os.path.join(OUTPUT_DIR, f"audit_sample_{i+1}.png")))
        time.sleep(1) 

    print("\nAll audit jobs submitted. Starting collection...")
    for job_id, filename in job_ids:
        poll_and_download(job_id, filename)

if __name__ == "__main__":
    main()
