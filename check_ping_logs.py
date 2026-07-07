import requests

BASE = "https://mariecoderinc--sdxl-multi-model-rtx6000-omniinferencertx-dad1ae.modal.run"

print("Checking /ping...")
try:
    r = requests.get(BASE + "/ping", timeout=60)
    print(f"Ping: {r.status_code} {r.text}")
except Exception as e:
    print(f"Ping failed: {e}")

print("Checking /logs...")
try:
    r = requests.get(BASE + "/logs", timeout=60)
    print(f"Logs: {r.status_code} {r.text[:200]}")
except Exception as e:
    print(f"Logs failed: {e}")
