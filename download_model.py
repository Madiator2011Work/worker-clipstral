"""Bake the pinned public Clipstral snapshot into the worker image."""
import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from handler import MODEL_DIR, MODEL_ID, MODEL_REVISION

MODEL_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}"
WEIGHTS_SIZE = 2_483_290_508
WEIGHTS_SHA256 = "e1ce98fbbe92b6110f5ce54a6e3dcc80d045f0b85409c63fae2358eb36e00641"
CHUNK_SIZE = 96_000_000
MODEL_FILES = (
    "LICENSE",
    "config.json",
    "configuration_mistral_contrastive.py",
    "image_processing_mistral_contrastive.py",
    "image_transforms.py",
    "modeling_mistral_contrastive.py",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def download(url, target, span=None):
    headers = {"User-Agent": "Clipstral Runpod worker", "Accept-Encoding": "identity"}
    if span is not None:
        start, end = span
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=70) as response:
                if span is not None and (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {start}-{end}/{WEIGHTS_SIZE}"
                ):
                    raise ValueError(f"Unexpected checkpoint range response for {start}-{end}")
                with target.open("wb") as file:
                    shutil.copyfileobj(response, file, 1024 * 1024)
            if span is not None and target.stat().st_size != end - start + 1:
                raise ValueError(f"Incomplete checkpoint range {start}-{end}")
            return target
        except (HTTPException, OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def download_snapshot(destination):
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        staging = Path(tmp)

        def download_part(start):
            end = min(start + CHUNK_SIZE, WEIGHTS_SIZE) - 1
            url = f"{MODEL_URL}/model.safetensors?part={start}"
            part = download(url, staging / str(start), (start, end))
            print(f"Downloaded checkpoint bytes {start}-{end}", flush=True)
            return part

        with ThreadPoolExecutor(max_workers=12) as executor:
            files = [executor.submit(download, f"{MODEL_URL}/{name}", staging / name)
                     for name in MODEL_FILES]
            parts = list(executor.map(download_part, range(0, WEIGHTS_SIZE, CHUNK_SIZE)))
            metadata = [file.result() for file in files]

        weights_file = staging / "model.safetensors"
        sha256 = hashlib.sha256()
        with weights_file.open("wb") as target:
            for part in parts:
                with part.open("rb") as source:
                    while block := source.read(4 * 1024 * 1024):
                        sha256.update(block)
                        target.write(block)
                part.unlink()
        if sha256.hexdigest() != WEIGHTS_SHA256:
            raise RuntimeError("Clipstral weights SHA-256 does not match the pinned snapshot")

        for file in [*metadata, weights_file]:
            file.replace(destination / file.name)
        print("Verified the pinned Clipstral checkpoint", flush=True)


if __name__ == "__main__":
    download_snapshot(Path(os.getenv("CLIPSTRAL_MODEL_DIR", MODEL_DIR)))
