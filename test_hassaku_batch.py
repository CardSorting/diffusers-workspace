import requests
import time
import sys
import os

BASE_URL = "https://mariecoderinc--sdxl-multi-model-a10g-model-web-app.modal.run"

PROMPTS = [
    "1girl, rem \\(re:zero\\), standing, masterpiece, highres, upper body",
    "1boy, male focus, white hair, red eyes, fantasy, sword, knight armor",
    "2girls, sisters, holding hands, sunset, beach, summer dress, wind",
    "1girl, sakura petals, kimono, japanese garden, cherry blossoms, spring"
]

def test_hassaku(prompt, output_name):
    print(f"\n--- Testing: {output_name} ---")
    print(f"Prompt: {prompt}")
    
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
                output_path = f"{output_name}.png"
                with open(output_path, "wb") as f:
                    f.write(status_resp.content)
                print(f"Image saved to {output_path}")
                return output_path
            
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
    results = []
    for i, prompt in enumerate(PROMPTS, 1):
        result = test_hassaku(prompt, f"hassaku_test_{i}")
        results.append(result)
        
    print("\n=== Summary ===")
    for i, result in enumerate(results, 1):
        status = "✓" if result else "✗"
        print(f"{status} Test {i}: {result or 'FAILED'}")
