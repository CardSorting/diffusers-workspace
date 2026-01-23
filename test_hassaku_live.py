import requests
import time
import sys

BASE_URL = "https://mariecoderinc--sdxl-multi-model-a10g-model-web-app.modal.run"

def test_hassaku_live():
    prompt = "1girl, rem (re:zero), standing, masterpiece, highres, upper body"
    print(f"Submitting job with prompt: {prompt}")
    
    payload = {
        "prompt": prompt,
        "model": "hassaku-xl"
    }
    
    try:
        resp = requests.post(f"{BASE_URL}/generate", json=payload)
        resp.raise_for_status()
        job_id = resp.json()["job_id"]
        print(f"Job ID: {job_id}")
        
        while True:
            status_resp = requests.get(f"{BASE_URL}/result/{job_id}")
            if status_resp.headers.get("content-type") == "image/png":
                with open("hassaku_test_result.png", "wb") as f:
                    f.write(status_resp.content)
                print("Image saved to hassaku_test_result.png")
                return "hassaku_test_result.png"
            
            data = status_resp.json()
            if data["status"] == "failed":
                print(f"Job failed: {data.get('error')}")
                return None
            
            print(f"Status: {data['status']}...")
            time.sleep(5)
            
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    result = test_hassaku_live()
    if not result:
        sys.exit(1)
