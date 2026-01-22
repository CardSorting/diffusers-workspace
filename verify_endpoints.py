import requests
import sys

URLS = {
    "A10G": "https://mariecoderinc--sdxl-multi-model-a10g-model-fastapi-app.modal.run",
    "H100": "https://mariecoderinc--sdxl-multi-model-h100-model-fastapi-app.modal.run"
}

failed = False
for name, url in URLS.items():
    print(f"Checking {name} at {url}...")
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            print(f"✅ {name}: OK ({resp.status_code})")
        else:
            print(f"❌ {name}: Failed ({resp.status_code})")
            failed = True
    except Exception as e:
        print(f"❌ {name}: Error - {e}")
        failed = True

if failed:
    sys.exit(1)
