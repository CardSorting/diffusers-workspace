import requests
import time
import os

BASE_URL = "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run"
OUTPUT_DIR = "tests_v0.5/character_samples"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CHARACTER_PROMPTS = [
    "A high-quality 2D concept art of a Gothic Lolita character, intricate lace dress, parasol, dark Victorian aesthetic, detailed accessories, masterpiece, high resolution, year 2026",
    "A stunning character design of a female Paladin in silver plate armor, blue cape, glowing holy sword, heroic pose, stained glass background, masterpiece, excellent, newest",
    "An arcane mage girl, floating magical tomes, swirling elemental energy, flowing robes with gold runes, mystical atmosphere, flagship quality, sharp focus, 8k",
    "A beautiful character in a high-tech modern kimono, cybernetic hair ornaments, neon fabric patterns, urban night background, masterpiece, year 2026, aesthetic",
    "A sleek female rogue in tactical black leather gear, dual daggers, mask, moonlit rooftop, dynamic shadows, game art style, masterpiece, newest, high resolution",
    "A seductive demon princess character, small wings and tail, elegant dark gown, throne room background, dramatic lighting, masterpiece, excellent, year 2026",
    "A vibrant magical girl character, transformation outfit with ribbons and stars, magical wand, sparkly background, anime style, newest, excellent, aesthetic",
    "A cool male character in urban techwear, oversized hoodie, combat boots, tactical harness, rainy city background, masterpiece, high resolution, year 2026"
]

def submit_job(prompt, index):
    print(f"Submitting character job {index+1}/8: {prompt[:50]}...")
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
    for i, prompt in enumerate(CHARACTER_PROMPTS):
        job_id = submit_job(prompt, i)
        job_ids.append((job_id, os.path.join(OUTPUT_DIR, f"character_{i+1}.png")))
        time.sleep(1) # Small delay between submissions

    print("\nAll character jobs submitted. Starting collection...")
    for job_id, filename in job_ids:
        poll_and_download(job_id, filename)

if __name__ == "__main__":
    main()
