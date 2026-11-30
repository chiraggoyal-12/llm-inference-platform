"""
Downloads everything the benchmark needs into the ./models folder:

  models/tinyllama-hf/   the original TinyLlama chat model (used by the Transformers backend)
  models/gguf/           two GGUF files of the same model (used by the llama.cpp backend)

Run it once:  python download_models.py
Running it again is safe: files that are already there are not downloaded again.
"""

import os

from huggingface_hub import hf_hub_download, snapshot_download

HF_REPO = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
GGUF_REPO = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"
GGUF_Q8_0_FILE = "tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
GGUF_Q4_K_M_FILE = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

# Paths are built from this file's folder, so the scripts work no matter
# which folder you run them from. benchmark.py imports these paths.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
HF_MODEL_DIR = os.path.join(MODELS_DIR, "tinyllama-hf")
GGUF_DIR = os.path.join(MODELS_DIR, "gguf")


def download_hf_model():
    print(f"Downloading {HF_REPO} (about 2.2 GB) ...")
    # Only the weights, config and tokenizer files are needed. Skipping the
    # README and eval files keeps the folder small and easy to inspect.
    snapshot_download(
        repo_id=HF_REPO,
        local_dir=HF_MODEL_DIR,
        allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
    )


def download_gguf_files():
    for filename in [GGUF_Q8_0_FILE, GGUF_Q4_K_M_FILE]:
        print(f"Downloading {GGUF_REPO}/{filename} ...")
        hf_hub_download(repo_id=GGUF_REPO, filename=filename, local_dir=GGUF_DIR)


def print_downloaded_files():
    print("\nFiles in ./models:")
    for folder in [HF_MODEL_DIR, GGUF_DIR]:
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                size_mb = os.path.getsize(path) / 1024 / 1024
                print(f"  {os.path.relpath(path, PROJECT_DIR):60s} {size_mb:8.1f} MB")


if __name__ == "__main__":
    download_hf_model()
    download_gguf_files()
    print_downloaded_files()
