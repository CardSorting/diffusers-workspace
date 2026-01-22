import modal
import os

app = modal.App("diag-vol")
vol = modal.Volume.from_name("sdxl-model-volume")

@app.function(volumes={"/vol": vol})
def list_vol():
    print("Listing /vol contents:")
    for root, dirs, files in os.walk("/vol"):
        for name in files:
            print(os.path.join(root, name))

if __name__ == "__main__":
    with app.run():
        list_vol.remote()
