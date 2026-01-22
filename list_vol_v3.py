import modal
import os

def list_files():
    try:
        vol = modal.Volume.lookup("sdxl-model-volume")
        print(f"Listing files in sdxl-model-volume:")
        for entry in vol.listdir("/"):
            print(f"- {entry.path}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    list_files()
