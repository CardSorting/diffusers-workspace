import modal
vol = modal.Volume.from_name("sdxl-model-volume")
for entry in vol.listdir("/"):
    print(f"PATH: {entry.path}")
