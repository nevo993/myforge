"""Download MyForge's initial model files into Forge's configured model root."""

import os
from pathlib import Path

REPO_ID = "Nevo399/pepega"
REVISION = "main"
MODELS = (
    ("Stable-diffusion", "oneObsession_v24.safetensors"),
    ("Lora", "bartolomeobari-000035.safetensors"),
)


def _valid_safetensors(path: Path) -> bool:
    """Check the safetensors structure without loading tensors into RAM or VRAM."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as contents:
            return bool(list(contents.keys()))
    except (OSError, ValueError, RuntimeError):
        return False
    except Exception:
        # SafetensorError is not necessarily a subclass of the errors above.
        return False


def download_default_models() -> None:
    if os.environ.get("MYFORGE_SKIP_DEFAULT_MODELS", "").lower() in ("1", "true", "yes"):
        print("[MyForge] Default model downloads disabled by environment.", flush=True)
        return

    from modules.paths_internal import models_path

    root = Path(models_path)

    for folder, filename in MODELS:
        directory = root / folder
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / filename

        if _valid_safetensors(target):
            print(f"[MyForge] Already available: {target}", flush=True)
            continue

        from huggingface_hub import hf_hub_download

        print(f"[MyForge] Downloading {filename} from {REPO_ID} ...", flush=True)
        try:
            hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                revision=REVISION,
                local_dir=str(directory),
                force_download=target.exists(),
            )
            if not _valid_safetensors(target):
                raise RuntimeError(f"Not a valid safetensors file: {target}")
        except Exception as exc:
            raise RuntimeError(
                f"MyForge could not download {filename} from {REPO_ID}. "
                "Check disk space, network access and (for a private/gated repository) HF_TOKEN."
            ) from exc

        print(f"[MyForge] Download complete: {target}", flush=True)
