import modal
import os
import shutil

app = modal.App("sdxl-model-migration")

# Define the existing NFS and the new Volume
nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol", create_if_missing=True)
vol = modal.Volume.from_name("sdxl-model-volume", create_if_missing=True)

@app.function(
    image=modal.Image.debian_slim(),
    network_file_systems={"/mnt/nfs": nfs},
    volumes={"/mnt/vol": vol},
    timeout=3600  # Allow 1 hour for migration
)
def migrate_models():
    print("Starting migration from NFS to Volume...")
    
    # List files in NFS
    nfs_path = "/mnt/nfs"
    vol_path = "/mnt/vol"
    
    files = [f for f in os.listdir(nfs_path) if f.endswith(".safetensors")]
    print(f"Found {len(files)} models to migrate: {files}")
    
    for filename in files:
        src = os.path.join(nfs_path, filename)
        dst = os.path.join(vol_path, filename)
        
        if os.path.exists(dst):
            print(f"Skipping {filename} (already exists in volume)")
            # Optional: check size/hash to verify? For now assume existence = success
            continue
            
        print(f"Copying {filename}...")
        try:
            shutil.copy2(src, dst)
            vol.commit() # Commit changes to volume after each file
            print(f"Successfully copied {filename}")
        except Exception as e:
            print(f"Failed to copy {filename}: {e}")
            
    print("Migration completed.")
    print(f"Contents of new volume: {os.listdir(vol_path)}")

@app.local_entrypoint()
def main():
    migrate_models.remote()
