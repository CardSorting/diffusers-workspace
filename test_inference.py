import requests
import os
import time

BASE_URL = "https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run"
OUTPUT_DIR = "/Users/bozoegg/.gemini/antigravity/brain/6502e738-ec75-4c4f-a5ad-ee7ce672dc2a"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "test_output.png")

def test_inference():
    print(f"Submitting inference request to {BASE_URL}/generate...")
    try:
        payload = {
            "prompt": "A highly detailed, professional photo of a futuristic cyberpunk city with neon lights, rain-slicked streets, and flying vehicles, cinematic lighting, 8k resolution, intricate details",
            "model": "wai-illustrious",
            "steps": 30,
            "cfg": 7.0,
            "width": 1024,
            "height": 1024
        }
        submit_resp = requests.post(f"{BASE_URL}/generate", json=payload, timeout=30)
        submit_resp.raise_for_status()
        job_id = submit_resp.json()["job_id"]
        print(f"Job submitted! ID: {job_id}. Polling for result...")

        start_time = time.time()
        while time.time() - start_time < 300: # 5 min timeout
            result_resp = requests.get(f"{BASE_URL}/result/{job_id}", timeout=30)
            if result_resp.status_code == 200:
                if result_resp.headers.get("Content-Type") == "image/png":
                    with open(OUTPUT_FILE, "wb") as f:
                        f.write(result_resp.content)
                    print(f"Success! Image saved to {OUTPUT_FILE}")
                    return True
                else:
                    status_data = result_resp.json()
                    print(f"Status: {status_data['status']}...")
                    if status_data['status'] == 'failed':
                        print(f"Job failed: {status_data.get('error')}")
                        return False
            else:
                print(f"Status code: {result_resp.status_code}")
            
            time.sleep(5)
        
        print("Polling timed out.")
        return False
    except Exception as e:
        print(f"Error during inference: {e}")
        return False

if __name__ == "__main__":
    test_inference()
