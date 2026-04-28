import os
from huggingface_hub import snapshot_download

BASE_MODEL_REPO = "BioMistral/BioMistral-7B"
BASE_LOCAL_DIR = "./models/base_biomistral"

os.makedirs(BASE_LOCAL_DIR, exist_ok=True)

snapshot_download(
    repo_id=BASE_MODEL_REPO,
    local_dir=BASE_LOCAL_DIR,
    local_dir_use_symlinks=False,
    token=os.getenv("HF_TOKEN")  # optional if model is public
)

print("Base model downloaded to:", BASE_LOCAL_DIR)