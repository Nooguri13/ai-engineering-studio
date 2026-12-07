"""Deploy the Studio to a Hugging Face Docker Space.

    HF_TOKEN=hf_xxx python scripts/deploy_space.py <user>/<space-name>

Needs a token with write access (https://huggingface.co/settings/tokens) and `pip install huggingface-hub`.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
FILES = ["Dockerfile", ".dockerignore", "scripts/preload_models.py", "backend/requirements.txt",
         "backend/app/**", "backend/sample_data/**", "frontend/**", "extension/**"]
IGNORE = ["**/node_modules/**", "**/dist/**", "**/__pycache__/**", "**/.venv/**", "**/.env", "**/.env.*",
          "backend/data/**"]
CARD = """---
title: AI Engineering Studio
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
short_description: RAG, embeddings, multi-model LLMs, speech and ML on free models
---

# AI Engineering Studio

Live demo of [{repo}](https://github.com/{repo}). It runs on free local Hugging Face models on a CPU Space, so
answers are slow (about 30 s for RAG chat) and uploaded data is wiped whenever the Space restarts.

**Shared sandbox:** there are no accounts, so every visitor sees and can delete everything uploaded here.
Do not upload private documents, audio or images.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("space", help="<user>/<space-name>")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--github-repo", default=os.environ.get("GITHUB_REPOSITORY", "Nooguri13/ai-engineering-studio"))
    args = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    if args.private:  # create_repo leaves an existing Space's visibility unchanged
        api.update_repo_settings(args.space, repo_type="space", private=True)
    api.upload_folder(repo_id=args.space, repo_type="space", folder_path=ROOT, allow_patterns=FILES,
                      ignore_patterns=IGNORE, delete_patterns=["backend/**", "frontend/**", "scripts/**", "extension/**"],
                      commit_message="Deploy AI Engineering Studio")
    api.upload_file(repo_id=args.space, repo_type="space", path_or_fileobj=CARD.format(repo=args.github_repo).encode(),
                    path_in_repo="README.md", commit_message="Update Space card")
    print(f"Deployed: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
