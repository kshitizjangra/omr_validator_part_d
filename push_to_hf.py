"""Push the v2 LoRA adapter to Hugging Face Hub.

Uploads only the top-level adapter files (not the intermediate checkpoint-*
subdirectories) to keep the repo small and easy to load.
"""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo, upload_folder

REPO_ID = "kshitizjangra/qwen2vl-omr-lora-v2"
LOCAL_DIR = Path("checkpoints/qwen2vl-omr-lora-v2")
TOKEN = os.environ.get("HF_TOKEN")

# Skip the per-checkpoint subfolders; only push the final consolidated adapter.
IGNORE = ["checkpoint-*", "checkpoint-*/*"]


def main() -> None:
    if not TOKEN:
        raise SystemExit("HF_TOKEN env var not set")
    if not LOCAL_DIR.is_dir():
        raise SystemExit(f"no adapter dir at {LOCAL_DIR}")

    api = HfApi(token=TOKEN)
    print(f"creating/getting repo {REPO_ID} (public)")
    create_repo(repo_id=REPO_ID, repo_type="model", private=False,
                exist_ok=True, token=TOKEN)

    print(f"uploading {LOCAL_DIR} -> {REPO_ID}")
    api.upload_folder(
        folder_path=str(LOCAL_DIR),
        repo_id=REPO_ID,
        repo_type="model",
        ignore_patterns=IGNORE,
        commit_message="Upload qwen2vl-omr-lora v2 (3-epoch continue-fine-tune on 1152 labeled sheets)",
    )
    print(f"done: https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
