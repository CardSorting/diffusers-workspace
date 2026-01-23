import modal
nfs = modal.NetworkFileSystem.from_name("sdxl-model-vol")

@modal.App("list-nfs").function(network_file_systems={"/nfs": nfs})
def list_nfs():
    import os
    for root, dirs, files in os.walk("/nfs"):
        for file in files:
            print(f"File: {os.path.join(root, file)}")

if __name__ == "__main__":
    with modal.App("list-nfs").run():
        list_nfs.remote()
