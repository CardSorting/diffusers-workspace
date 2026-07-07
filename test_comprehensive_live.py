import requests
import time
import sys
import threading

ENDPOINT_URL = "https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run"

TEST_CASES = [
    # Phase 2: Refinements (Lighting, Comp, Conflict, Text)
    {"name": "neon_city", "prompt": "cyberpunk city, neon lights", "model": "swijtspot-no1"},
    {"name": "text_sign", "prompt": "a neon sign with text 'OPEN'", "model": "swijtspot-no1"},
    
    # Phase 3: Enhancers, Era, Color
    {"name": "turbo_cat", "prompt": "a cat", "model": "swijtspot-no1"},
    {"name": "vintage_diner", "prompt": "vintage 1950s diner", "model": "swijtspot-no1"},
    {"name": "monochrome_sketch", "prompt": "charcoal sketch of a tree, monochrome", "model": "swijtspot-no1"},

    # Phase 4: Mediums, Moods, Scenery
    {"name": "3d_robot", "prompt": "3d render of a cute robot", "model": "swijtspot-no1"},
    {"name": "cute_ghost", "prompt": "cute kawaii ghost", "model": "swijtspot-no1"},
    {"name": "scenery_forest", "prompt": "mystical forest landscape, no humans", "model": "swijtspot-no1"},
    
    # Phase 5: Artifact Precision & Anti-Censorship
    {"name": "lofi_glitch", "prompt": "analog horror, vhs glitch style", "model": "swijtspot-no1"}, # Should look grainy/glitchy
    {"name": "clean_portrait", "prompt": "studio portrait of a woman, 8k", "model": "swijtspot-no1"}, # Should be ultra-clean
]

def run_generation(test_case):
    name = test_case["name"]
    prompt = test_case["prompt"]
    print(f"[{name}] Starting generation for: '{prompt}'")
    
    payload = {
        "prompt": prompt,
        "negative_prompt": "", # System fills this!
        "model": test_case["model"],
        "steps": 25, # Speed up slightly
        "width": 1024,
        "height": 1024,
        "cfg": 7.0,
        "scheduler": "Euler a"
    }
    
    try:
        resp = requests.post(f"{ENDPOINT_URL}/generate", json=payload)
        resp.raise_for_status()
        job_id = resp.json()["job_id"]
        
        start_time = time.time()
        while True:
            status_resp = requests.get(f"{ENDPOINT_URL}/result/{job_id}")
            
            if status_resp.headers.get("content-type") == "image/png":
                filename = f"comp_out_{name}.png"
                with open(filename, "wb") as f:
                    f.write(status_resp.content)
                print(f"[{name}] Success! Saved to {filename}")
                return
            
            status_data = status_resp.json()
            status = status_data.get("status")
            if status == "failed":
                print(f"[{name}] Failed: {status_data.get('error')}")
                return
            
            if time.time() - start_time > 300:
                print(f"[{name}] Timeout")
                return
                
            time.sleep(2)
            
    except Exception as e:
        print(f"[{name}] Error: {e}")

def main():
    threads = []
    print(f"Launching {len(TEST_CASES)} tests...")
    for case in TEST_CASES:
        t = threading.Thread(target=run_generation, args=(case,))
        threads.append(t)
        t.start()
        time.sleep(0.5) # Gentle start stagger
        
    for t in threads:
        t.join()
        
    print("All tests completed.")

if __name__ == "__main__":
    main()
