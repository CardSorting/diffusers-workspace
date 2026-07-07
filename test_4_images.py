import requests
import time
import sys
import threading

ENDPOINT_URL = "https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run"

TEST_CASES = [
    {"name": "turbo_cat", "prompt": "a cat", "model": "swijtspot-no1"}, # Tests Turbo Booster (General Path)
    {"name": "vintage_car", "prompt": "vintage 1950s car", "model": "swijtspot-no1"}, # Tests Era Enforcement (General Path)
    {"name": "cute_monster", "prompt": "cute fluffy monster", "model": "swijtspot-no1"}, # Tests Mood Enforcement (General Path)
    {"name": "scenery_mountains", "prompt": "beautiful mountains, scenery", "model": "swijtspot-no1"}, # Tests Scenery Safeguard (General Path)
]

def run_generation(test_case):
    name = test_case["name"]
    prompt = test_case["prompt"]
    print(f"[{name}] Starting generation for: '{prompt}'")
    
    payload = {
        "prompt": prompt,
        "negative_prompt": "", # Let the backend fill this!
        "model": test_case["model"],
        "steps": 30,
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
                filename = f"test_out_{name}.png"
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
    for case in TEST_CASES:
        t = threading.Thread(target=run_generation, args=(case,))
        threads.append(t)
        t.start()
        
    for t in threads:
        t.join()
        
    print("All tests completed.")

if __name__ == "__main__":
    main()
