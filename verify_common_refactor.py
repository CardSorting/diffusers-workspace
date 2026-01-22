import sys
import os

print("Checking syntax...")
files = [
    "sdxl_common.py",
    "modal_sdxl_a10g.py",
    "modal_sdxl_h100.py"
]

for filename in files:
    path = os.path.join("/Users/bozoegg/Desktop/diffusers-model", filename)
    try:
        with open(path, "r") as f:
            compile(f.read(), filename, "exec")
        print(f"OK: {filename}")
    except Exception as e:
        print(f"FAIL: {filename} - {e}")
        sys.exit(1)

print("\nAll files passed syntax check.")
