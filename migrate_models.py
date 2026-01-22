
import subprocess
import os
import sys

# Constants
SOURCE_PROFILE = "cardsorting"
TARGET_PROFILE = "mariecoderinc"
VOLUME_NAME = "sdxl-model-volume"

def run_cmd(cmd, env=None):
    """Runs a shell command and returns stdout."""
    final_env = os.environ.copy()
    if env:
        final_env.update(env)
    
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=final_env)
    if result.returncode != 0:
        print(f"Error command failed: {result.stderr}")
        return None
    return result.stdout.strip()

def list_volume_files(profile):
    """Parses `modal volume ls` output."""
    output = run_cmd(f"modal volume ls {VOLUME_NAME}", env={"MODAL_PROFILE": profile})
    if not output:
        return []
    
    # Skip header
    lines = output.splitlines()
    files = []
    # Output format is table, but we can try to parse filenames
    # This is brittle if output format changes, but let's see.
    # Actually, `modal volume ls` usually just lists names if we are lucky?
    # No, it's a table.
    # Let's try `modal volume ls VOLUME_NAME /` to see if it lists plain files?
    # The previous output showed a table `Directory listing of '/' ...`
    
    # Alternative: Use Python Modal SDK to list files?
    # Can we do `modal.Volume.from_name(..., profile=...).listdir("/")`?
    # SDK usually relies on current profile.
    
    # Let's try parsing the table.
    # ┏━━━━━━┳━━━━━...
    # ┃ File ┃ Type ...
    # ┡━━━━━━╇━━━━━...
    # │ Name │ file ...
    
    # We can assume the first column is the filename.
    # But names are truncated with '…'.
    return lines

def main():
    print("Starting migration...")
    
    # We can't easily parse truncated names.
    # Let's rely on the known list from modal_sdxl.py but verify existence
    KNOWN_FILES = [
        "RealESRGAN_x4plus_anime_6B.pth",
        "waiIllustriousSDXL_v160.safetensors",
        "scyraxPastelCore_v121.safetensors", 
        "perfectrsbmixIllustrious_definitivelambda.safetensors", 
        "graycolor_v17.safetensors",
        "aniDetox_sketchsmith.safetensors", 
        "novaFurryXL_ilV140.safetensors", 
        "swijtspot_no1.safetensors", 
        "animij_v7.safetensors"
    ]

    for filename in KNOWN_FILES:
        print(f"\nProcessing {filename}...")
        
        # Check if already local
        if os.path.exists(filename):
            print("File exists locally. Skipping download.")
        else:
            print(f"Downloading {filename} from {SOURCE_PROFILE}...")
            # Try download
            res = run_cmd(f"modal volume get {VOLUME_NAME} {filename} .", env={"MODAL_PROFILE": SOURCE_PROFILE})
            if res is None:
                print(f"Failed to download {filename}. It might not exist in source volume.")
                continue

        # Upload
        print(f"Uploading {filename} to {TARGET_PROFILE}...")
        run_cmd(f"modal volume put {VOLUME_NAME} {filename}", env={"MODAL_PROFILE": TARGET_PROFILE})

if __name__ == "__main__":
    main()
