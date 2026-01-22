import modal
import os
import shutil
import time

app = modal.App("sdxl-model-migration-v2")

# Define the existing NFS and the new Volume
nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol", create_if_missing=True)
vol = modal.Volume.from_name("sdxl-model-volume", create_if_missing=True)

@app.function(
    image=modal.Image.debian_slim(),
    network_file_systems={"/mnt/nfs": nfs},
    volumes={"/mnt/vol": vol},
    timeout=7200,  # 2 hours
    cpu=2.0 # Give it a bit more CPU for I/O ops
)
def migrate_models_chunked():
    print("Starting robust migration from NFS to Volume...")
    
    nfs_path = "/mnt/nfs"
    vol_path = "/mnt/vol"
    
    files = [f for f in os.listdir(nfs_path) if f.endswith(".safetensors")]
    print(f"Found {len(files)} models to migrate: {files}")
    
    for filename in files:
        src = os.path.join(nfs_path, filename)
        dst = os.path.join(vol_path, filename)
        
        if os.path.exists(dst):
            # Verify size
            src_size = os.path.getsize(src)
            dst_size = os.path.getsize(dst)
            if src_size == dst_size:
                print(f"Skipping {filename} (already exists and size matches)")
                continue
            else:
                print(f"File {filename} exists but size differs ({dst_size} vs {src_size}). Overwriting...")
        
        print(f"Copying {filename} ({os.path.getsize(src) / 1024 / 1024 / 1024:.2f} GB)...")
        
        # Manual copy with progress
        start_time = time.time()
        with open(src, 'rb') as fsrc:
            with open(dst, 'wb') as fdst:
                copied = 0
                while True:
                    buf = fsrc.read(1024*1024*10) # 10MB chunks
                    if not buf:
                        break
                    fdst.write(buf)
                    copied += len(buf)
                    # Print progress every 500MB
                    if copied % (1024*1024*500) == 0:
                        elapsed = time.time() - start_time
                        speed = copied / (1024*1024) / elapsed
                        print(f"  Transferred {copied / 1024 / 1024:.0f} MB... ({speed:.1f} MB/s)")
        
        vol.commit()
        total_time = time.time() - start_time
        print(f"Successfully copied {filename} in {total_time:.1f}s")
            
    print("Migration completed.")
    print(f"Contents of new volume: {os.listdir(vol_path)}")

@app.local_entrypoint()
def main():
    migrate_models_chunked.remote()
