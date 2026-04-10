import requests
import time
import os

BASE_URL = "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run"
OUTPUT_DIR = "tests_v0.5/popular_characters"
os.makedirs(OUTPUT_DIR, exist_ok=True)

POPULAR_PROMPTS = [
    "raiden shogun (genshin impact), masterpiece, best quality, newest, high resolution, year 2026, excellent, aesthetic, purple hair, glowing eyes, musou no hitotachi, lightning surroundings, dynamic perspective, cinematic lighting",
    "frieren (sousou no frieren), masterpiece, best quality, newest, high resolution, year 2026, excellent, aesthetic, white hair, long ears, elf, holding staff, ancient ruins background, soft sunlight, highly detailed",
    "amiya (arknights), masterpiece, best quality, newest, high resolution, year 2026, excellent, aesthetic, donkey ears, black coat, multiple rings, blue flames, Rhodes Island hallway background, cool lighting, moody atmosphere",
    "2B (nier automata), masterpiece, best quality, newest, high resolution, year 2026, excellent, aesthetic, short white hair, black blindfold, gothic lolita combat dress, wielding katana, ruined city background, dramatic shadows, futuristic",
    "jinx (arcane), masterpiece, best quality, newest, high resolution, year 2026, excellent, aesthetic, long blue braids, cloud tattoos, crazy expression, holding fishbones rocket launcher, neon Zaun background, colorful graffiti, volumetric lighting",
    "tifa lockhart, masterpiece, best quality, newest, high resolution, year 2026, excellent, aesthetic, long hair, white tank top, black suspenders, combat gloves, sector 7 slums background, sunset lighting, beautiful face",
    "power (chainsaw man), masterpiece, best quality, newest, high resolution, year 2026, excellent, aesthetic, blonde hair, red horns, sharp teeth, fiend, messy outfit, blood weapons, city street background, gritty atmosphere",
    "hatsune miku, masterpiece, best quality, newest, high resolution, year 2026, excellent, aesthetic, long teal twin tails, futuristic idol outfit, neon glow, concert stage background, laser beams, cinematic angle, vibrant colors"
]

def submit_job(prompt, index):
    print(f"Submitting popular character job {index+1}/8: {prompt[:50]}...")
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
    for i, prompt in enumerate(POPULAR_PROMPTS):
        job_id = submit_job(prompt, i)
        job_ids.append((job_id, os.path.join(OUTPUT_DIR, f"char_{i+1}.png")))
        time.sleep(1) # Small delay between submissions

    print("\nAll popular character jobs submitted. Starting collection...")
    for job_id, filename in job_ids:
        poll_and_download(job_id, filename)

if __name__ == "__main__":
    main()
