import requests
import time
import sys

ENDPOINT_URL = "https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run"

def test_generation():
    print(f"Testing endpoint: {ENDPOINT_URL}")
    
    # payload to trigger our bolt-on logic
    payload = {
        "prompt": "1girl, anime",
        "negative_prompt": "",
        "model": "wai-illustrious", # Triggers anime logic
        "steps": 30,
        "width": 1024,
        "height": 1024,
        "cfg": 7.0,
        "scheduler": "Euler a"
    }
    
    try:
        # 1. Submit Job
        print(f"Submitting job with payload: {payload['prompt']}...")
        resp = requests.post(f"{ENDPOINT_URL}/generate", json=payload)
        resp.raise_for_status()
        data = resp.json()
        job_id = data["job_id"]
        print(f"Job submitted. ID: {job_id}")
        
        # 2. Poll Status
        start_time = time.time()
        while True:
            status_resp = requests.get(f"{ENDPOINT_URL}/result/{job_id}")
            
            # If 200 and image/png, we are done
            if status_resp.headers.get("content-type") == "image/png":
                print(f"Generation successful! Received image bytes: {len(status_resp.content)} bytes.")
                with open("test_output_anime.png", "wb") as f:
                    f.write(status_resp.content)
                print("Saved to test_output_anime.png")
                break
                
            # If JSON, check status
            status_data = status_resp.json()
            status = status_data.get("status")
            print(f"Status: {status}...")
            
            if status == "failed":
                print(f"Job failed: {status_data.get('error')}")
                sys.exit(1)
            
            if time.time() - start_time > 300: # 5 min timeout
                print("Timeout waiting for job.")
                sys.exit(1)
                
            time.sleep(2)
            
    except Exception as e:
        print(f"Test failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    test_generation()
