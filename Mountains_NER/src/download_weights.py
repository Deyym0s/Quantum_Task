import argparse
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_HF_REPO_ID = "Deym0s/mountain-ner-deberta-v3"

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO_ROOT / "models" / "mountain-ner-model-final"

REQUIRED_FILES = [
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "spm.model",
]
WEIGHT_FILE_CANDIDATES = ["model.safetensors", "pytorch_model.bin"]


def weights_already_present() -> bool:
    if not MODEL_DIR.exists():
        return False
    has_required = all((MODEL_DIR / f).exists() for f in REQUIRED_FILES)
    has_weights = any((MODEL_DIR / f).exists() for f in WEIGHT_FILE_CANDIDATES)
    return has_required and has_weights


def ensure_hf_hub_installed():
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print("huggingface_hub not found, installing it...")
        subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub"], check=True)


def download(repo_id: str):
    from huggingface_hub import snapshot_download

    print(f"Downloading weights from Hugging Face Hub repo: {repo_id}")
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(MODEL_DIR),
        local_dir_use_symlinks=False,
    )


def verify_or_fail():
    missing_required = [f for f in REQUIRED_FILES if not (MODEL_DIR / f).exists()]
    has_weights = any((MODEL_DIR / f).exists() for f in WEIGHT_FILE_CANDIDATES)

    if missing_required or not has_weights:
        print("ERROR: the downloaded repo does not look like a complete model folder.")
        if missing_required:
            print(f"  Missing files: {missing_required}")
        if not has_weights:
            print(f"  Missing one of: {WEIGHT_FILE_CANDIDATES}")
        print(f"  Check the contents of: {MODEL_DIR}")
        sys.exit(1)

    print(f"OK — model weights ready at: {MODEL_DIR}")


def main():
    parser = argparse.ArgumentParser(
        description="Download and place the Mountains NER model weights from the Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id", default=DEFAULT_HF_REPO_ID,
        help="Hugging Face Hub repo id to download from (defaults to the id baked into this script).",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download even if the weights already look present.",
    )
    args = parser.parse_args()

    if weights_already_present() and not args.force:
        print(f"Model weights already present at {MODEL_DIR}, skipping download.")
        print("(use --force to re-download anyway)")
        return

    if MODEL_DIR.exists() and args.force:
        shutil.rmtree(MODEL_DIR)

    ensure_hf_hub_installed()
    download(args.repo_id)
    verify_or_fail()


if __name__ == "__main__":
    main()
