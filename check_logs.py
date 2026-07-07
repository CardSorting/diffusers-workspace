import requests

URL = "https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run/logs"

try:
    print(f"Fetching logs from {URL}...")
    r = requests.get(URL)
    print("--- LOG START ---")
    print(r.text)
    print("--- LOG END ---")
except Exception as e:
    print(f"Error fetching logs: {e}")
