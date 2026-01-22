import modal
import os

app = modal.App("list-vol")
vol = modal.Volume.from_name("sdxl-model-volume")

@app.function(volumes={"/vol": vol})
def get_list():
    return os.listdir("/vol")

if __name__ == "__main__":
    with app.run():
        files = get_list.remote()
        print("FILES_START")
        for f in files:
            print(f)
        print("FILES_END")
