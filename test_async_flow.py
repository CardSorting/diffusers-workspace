import requests
import time
import sys

# Test A10G Endpoint by default
# BASE_URL = "https://mariecoderinc--sdxl-multi-model-h100-model-web.modal.run"
BASE_URL = "https://mariecoderinc--sdxl-multi-model-a10g-model-web.modal.run"

def test_flow():
    print(f"Testing Async Flow against: {BASE_URL}")
    
    # 1. Health Check
    try:
        r = requests.get(BASE_URL + "/")
        print(f"Health Check: {r.status_code}")
        if r.status_code != 200:
            print(f"Health check failed text: {r.text}")
            return
    except Exception as e:
        print(f"Health check failed: {e}")
        return

    # 2. Submit Job
    prompt = "A cute robot solving a rubiks cube, 4k, isometric"
    print(f"Submitting job with prompt: '{prompt}'...")
    
    submit_url = f"{BASE_URL}/generate"
    try:
        resp = requests.post(submit_url, json={
            "prompt": prompt,
            "steps": 20, # Keep it fast
            "width": 1024,
            "height": 1024
        })
        resp.raise_for_status()
        data = resp.json()
        job_id = data["job_id"]
        print(f"Job Submitted! ID: {job_id}")
    except Exception as e:
        print(f"Submission failed: {e}")
        if 'resp' in locals():
            print(f"Response: {resp.text}")
        return

    # 3. Poll
    poll_url = f"{BASE_URL}/result/{job_id}"
    start_time = time.time()
    while True:
        if time.time() - start_time > 300: # 5 min timeout (allows for cold start)
            print("Timeout waiting for job completion.")
            break
            
        try:
            r = requests.get(poll_url)
            
            if r.headers.get("content-type") == "image/png":
                print(f"Success! Received image ({len(r.content)} bytes).")
                with open(f"test_{job_id}.png", "wb") as f:
                    f.write(r.content)
                print(f"Saved to test_{job_id}.png")
                break
                
            data = r.json()
            status = data.get("status")
            print(f"Status: {status}...")
            
            if status == "failed":
                print(f"Job failed: {data.get('error')}")
                break
            
            time.sleep(2)
        except Exception as e:
            print(f"Polling error: {e}")
            time.sleep(2)

if __name__ == "__main__":
    test_flow()
