"""Runpod queue handler for the pinned Mistral Clipstral model."""
import base64
import binascii
import io
import json
import os
import sys
import time
import uuid

MODEL_ID = "mistralai/Mistral-Multimodal-Embed-1B"
MODEL_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
EMBEDDING_DIM = 1024
MAX_TEXT_TOKENS = 1024
MAX_IMAGE_BYTES = 1024 * 1024
MAX_MEDIA_B64 = 8_000_000
MODEL_DIR = "/opt/model"


def read_input(job):
    payload = job.get("input")
    if not isinstance(payload, dict) or set(payload) != {"modality", "items"}:
        raise ValueError("input must contain modality and items")

    modality, items = payload["modality"], payload["items"]
    if not isinstance(items, list):
        raise ValueError("items must be an array")

    if modality == "text":
        if not 1 <= len(items) <= 8:
            raise ValueError("a text job requires 1–8 items")
        if any(not isinstance(item, str) or not item.strip() or len(item) > 16000
               for item in items):
            raise ValueError("each text must have content and at most 16000 characters")
        return modality, items

    if modality == "image" and 1 <= len(items) <= 4:
        frames = items
    elif (modality == "video" and len(items) == 1 and isinstance(items[0], list)
          and 1 <= len(items[0]) <= 16):
        frames = items[0]
    else:
        raise ValueError("send 1–4 images or one video with 1–16 ordered frames")

    max_encoded_image_bytes = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
    if any(not isinstance(frame, str) or not 1 <= len(frame) <= max_encoded_image_bytes
           for frame in frames):
        raise ValueError("each image or frame must be a base64 string up to 1 MiB decoded")
    if sum(map(len, frames)) > MAX_MEDIA_B64:
        raise ValueError("combined base64 media may not exceed 8000000 bytes")
    return modality, frames


def decode_image(encoded):
    from PIL import Image, ImageOps

    try:
        data = base64.b64decode(encoded, validate=True)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError("image or frame exceeds 1 MiB")
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as image:
            if max(image.size) > 4096 or getattr(image, "n_frames", 1) != 1:
                raise ValueError("send a still image with both dimensions at most 4096 px")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (binascii.Error, Image.DecompressionBombError, OSError) as exc:
        raise ValueError("expected a valid base64-encoded JPEG or PNG") from exc


class Clipstral:
    def __init__(self):
        started = time.perf_counter()
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        self.torch = torch
        self.device = os.getenv("CLIPSTRAL_DEVICE", "cuda")
        if self.device not in ("cuda", "cpu"):
            raise ValueError("CLIPSTRAL_DEVICE must be cuda or cpu")
        self.on_gpu = self.device == "cuda"
        if self.on_gpu and not (torch.cuda.is_available()
                                and torch.cuda.is_bf16_supported(including_emulation=False)):
            raise RuntimeError("Clipstral requires a CUDA GPU with native BF16 support")
        self.dtype = torch.bfloat16 if self.on_gpu else torch.float32

        source = os.getenv("CLIPSTRAL_MODEL_DIR", MODEL_DIR)
        load = {"trust_remote_code": True, "local_files_only": True}
        self.model = AutoModel.from_pretrained(
            source, dtype=self.dtype, use_safetensors=True, **load
        ).eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(source, **load)
        self.image_processor = AutoImageProcessor.from_pretrained(source, **load)
        self.video_processor = AutoImageProcessor.from_pretrained(source, size=224, **load)

        if self.on_gpu:
            torch.cuda.synchronize()
        self.startup_ms = self.elapsed_ms(started)
        self.worker_instance = uuid.uuid4().hex
        print(json.dumps({"event": "clipstral_ready", "model_revision": MODEL_REVISION,
                          "model_startup_ms": self.startup_ms, "worker_instance": self.worker_instance}),
              file=sys.stderr, flush=True)

    @staticmethod
    def elapsed_ms(started):
        return round((time.perf_counter() - started) * 1000, 3)

    def text_features(self, texts):
        tokens = self.tokenizer(texts, padding=True, return_tensors="pt")
        if tokens.input_ids.shape[1] > MAX_TEXT_TOKENS:
            raise ValueError("each text may contain at most 1024 model input tokens including BOS/EOS")
        features = self.model.get_text_features(
            tokens.input_ids.to(self.device), tokens.attention_mask.to(self.device)
        )
        return features, int(tokens.attention_mask.sum())

    def vision_features(self, modality, encoded):
        images = [decode_image(item) for item in encoded]
        if modality == "image":
            pixels = self.image_processor(images)["pixel_values"]
            return self.model.get_image_features([
                pixel.to(device=self.device, dtype=self.dtype) for pixel in pixels
            ])

        if len({image.size for image in images}) != 1:
            raise ValueError("all frames in a video must have the same dimensions")
        frames = self.video_processor(images)["pixel_values"]
        clip = self.torch.stack(frames).to(device=self.device, dtype=self.dtype)
        return self.model.get_video_features([clip])

    def handle(self, job):
        modality, items = read_input(job)
        started = time.perf_counter()
        if self.on_gpu:
            self.torch.cuda.reset_peak_memory_stats()

        tokens = None
        with self.torch.inference_mode():
            if modality == "text":
                features, tokens = self.text_features(items)
            else:
                features = self.vision_features(modality, items)
            embeddings = features.float().cpu().tolist()

        metrics = {
            "worker_instance": self.worker_instance,
            "model_startup_ms": self.startup_ms,
            "handler_ms": self.elapsed_ms(started),
            "device": self.torch.cuda.get_device_name() if self.on_gpu else "cpu",
            "precision": "bf16" if self.on_gpu else "fp32",
        }
        if self.on_gpu:
            metrics["peak_cuda_allocated_mib"] = round(
                self.torch.cuda.max_memory_allocated() / (1024 ** 2), 1
            )
        if tokens is not None:
            metrics["input_tokens"] = tokens
        return {"model": MODEL_ID, "revision": MODEL_REVISION, "modality": modality,
                "dimensions": EMBEDDING_DIM, "embeddings": embeddings, "metrics": metrics}


if __name__ == "__main__":
    import runpod

    worker = Clipstral()
    runpod.serverless.start({"handler": worker.handle})
