import requests

URL = "https://mariecoderinc--sdxl-multi-model-a10g-model-fastapi-app.modal.run/logs"

try:
    print(f"Fetching logs from {URL}...")
    r = requests.get(URL)
    print("--- LOG START ---")
    print(r.text)
    print("--- LOG END ---")
except Exception as e:
    print(f"Error fetching logs: {e}")
