import requests
import time
import os

BASE_URL = "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run"
OUTPUT_DIR = "tests_v0.5/reverted_settings"
os.makedirs(OUTPUT_DIR, exist_ok=True)

REVERTED_PROMPTS = [
    "A professional game concept art of a futuristic warrior, intricate mechanical armor, sleek carbon fiber textures, tactical glowing visor, standing in a sci-fi armory, flagship quality, masterpiece, best quality, aesthetic",
    "A high-quality character design sheet of a cyberpunk assassin, multiple views, sleek leather outfit, neon accents, tactical gear, game art style, masterpiece, best quality, aesthetic",
    "A breathtaking landscape of a floating celestial city, arcane architecture, waterfalls falling into the abyss, ethereal lighting, clouds and sunset, masterpiece, best quality, aesthetic",
    "An intricate 2D game asset of an ornate magical staff, glowing crystal core, gold filigree, wood carvings, isometric view, white background, masterpiece, best quality, aesthetic",
    "A stunning portrait of a space explorer girl, detailed spacesuit with patch labels, reflection on the helmet visor, starbase background, cinematic lighting, masterpiece, best quality, aesthetic",
    "A complex character design of a Victorian steampunk automaton, brass gears, steam pipes, mechanical wings, industrial-grade productivity, masterpiece, best quality, aesthetic",
    "A vibrant anime girl in a complex streetwear outfit, layered jackets, sneakers, urban rooftop at night, neon signs, dynamic perspective, masterpiece, best quality, aesthetic",
    "A detailed concept art of a mecha-dragon, dragon scales with metal plates, fire breathing, soaring through a volcanic landscape, epic scale, masterpiece, best quality, aesthetic"
]

def submit_job(prompt, index):
    print(f"Submitting reverted job {index+1}/8: {prompt[:50]}...")
    # We don't pass steps/cfg/scheduler so it uses the new (reverted) server-side defaults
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
    for i, prompt in enumerate(REVERTED_PROMPTS):
        job_id = submit_job(prompt, i)
        job_ids.append((job_id, os.path.join(OUTPUT_DIR, f"rev_sample_{i+1}.png")))
        time.sleep(1) 

    print("\nAll reverted jobs submitted. Starting collection...")
    for job_id, filename in job_ids:
        poll_and_download(job_id, filename)

if __name__ == "__main__":
    main()
