import sys
import os

print("Checking syntax...")
# Root directory of the workspace
ROOT = "/Users/bozoegg/Desktop/diffusers-workspace"

files = [
    "common/config.py",
    "common/engine.py",
    "common/models.py",
    "common/nova_utils.py",
    "modal_sdxl_rtx6000.py"
]

for filename in files:
    path = os.path.join(ROOT, filename)
    try:
        with open(path, "r") as f:
            compile(f.read(), filename, "exec")
        print(f"OK: {filename}")
    except Exception as e:
        print(f"FAIL: {filename} - {e}")
        sys.exit(1)

print("\nAll files passed syntax check.")
