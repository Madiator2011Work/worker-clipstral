"""Semantic smoke tests and a serial Runpod queue benchmark."""
import argparse
import copy
import json
import math
import os
import re
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen

from handler import EMBEDDING_DIM, MODEL_ID, MODEL_REVISION

HUB_TESTS = Path(__file__).with_name(".runpod") / "tests.json"


def verify(output, payload):
    if (output["model"] != MODEL_ID or output["revision"] != MODEL_REVISION
            or output["modality"] != payload["modality"]
            or output["dimensions"] != EMBEDDING_DIM):
        raise ValueError("unexpected model, revision, modality, or dimensions")
    vectors = output["embeddings"]
    if len(vectors) != len(payload["items"]):
        raise ValueError("unexpected embedding count")
    for vector in vectors:
        if len(vector) != EMBEDDING_DIM or not all(math.isfinite(value) for value in vector):
            raise ValueError("incorrect dimension or non-finite embedding")
        if not math.isclose(math.hypot(*vector), 1.0, abs_tol=0.002):
            raise ValueError("embedding is not unit normalized")
    return vectors


def remote_caller(endpoint):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", endpoint):
        raise ValueError("provide a Runpod endpoint ID")
    api_key = os.environ["RUNPOD_API_KEY"]
    url = f"https://api.runpod.ai/v2/{endpoint}"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def fetch(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        with urlopen(Request(url + path, data=data, headers=headers), timeout=95) as response:
            return json.load(response)

    def call(payload):
        started = time.monotonic()
        result = fetch("/runsync?wait=90000", {"input": payload})
        while result["status"] in {"IN_QUEUE", "IN_PROGRESS"}:
            if time.monotonic() - started > 240:
                raise TimeoutError(f"Runpod job did not finish in time, job ID {result['id']}")
            time.sleep(0.5)
            result = fetch(f"/status/{result['id']}")
        return result

    return call


def collect(call, name, payload, rows):
    started = time.perf_counter()
    job = call(payload)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    if job["status"] != "COMPLETED" or "output" not in job:
        raise RuntimeError(f"job {job.get('id')} failed with status {job['status']}")
    output = job["output"]
    vectors = verify(output, payload)
    rows.append({"case": name, "job_id": job.get("id"), "client_ms": elapsed_ms,
                 "queue_delay_ms": job.get("delayTime"),
                 "execution_ms": job.get("executionTime"), "embeddings": len(vectors),
                 **output["metrics"]})
    return vectors


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def smoke(call, tests, rows):
    first, translated, unrelated, identical = collect(
        call, "multilingual_text", tests["multilingual_text"], rows
    )
    if dot(first, identical) < 0.999 or dot(first, translated) <= dot(first, unrelated):
        raise ValueError("text embeddings failed the duplicate or translation check")
    windmill, boat = collect(call, "image_pair", tests["image_pair"], rows)
    clip, = collect(call, "video_embedding", tests["video_embedding"], rows)
    image_margin = dot(first, windmill) - dot(first, boat)
    video_margin = dot(first, clip) - dot(unrelated, clip)
    if min(image_margin, video_margin) <= 0:
        raise ValueError("image or video embeddings failed the cross-modal ranking check")

    invalid = call({"modality": "image", "items": ["invalid-base64"]})
    if invalid["status"] != "FAILED":
        raise RuntimeError(f"invalid image returned {invalid['status']}")
    collect(call, "recovery_text", tests["multilingual_text"], rows)

    return {"text_translation_margin": round(dot(first, translated) - dot(first, unrelated), 4),
            "image_text_margin": round(image_margin, 4), "video_text_margin": round(video_margin, 4),
            "invalid_image_failed": True, "text_after_failure_passed": True}


def benchmark_cases(tests):
    text = [
        f"Catalog record {index}. " + sentence * 10
        for index, sentence in enumerate([
            "A windmill stands at the edge of a field in late summer. ",
            "Un voilier traverse la baie pendant que le ciel s'éclaircit. ",
            "Een fiets staat bij de ingang van het station in de regen. ",
            "Un tren regional cruza el valle al amanecer. ",
            "Eine Gruppe von Kindern joggt auf einem Waldweg. ",
            "A family watches a small flock of birds from the footbridge. ",
            "Um pequeno barco de pesca regressa ao porto. ",
            "Una nuvola bassa copre la cima della montagna. ",
        ])
    ]
    video = copy.deepcopy(tests["video_embedding"])
    video["items"][0] *= 8
    return {"text_b1": {"modality": "text", "items": text[:1]},
            "text_b8": {"modality": "text", "items": text},
            "image_b2": tests["image_pair"], "video_16f_b1": video}


def summarize(samples, usd_per_hour=None):
    latencies = sorted(sample["client_ms"] for sample in samples)
    seconds = sum(latencies) / 1000
    count = sum(sample["embeddings"] for sample in samples)
    result = {"requests": len(samples), "client_p50_ms": statistics.median(latencies),
              "embeddings_per_s": round(count / seconds, 3),
              "worker_instances": sorted({sample["worker_instance"] for sample in samples})}
    if len(samples) >= 30:
        result["client_p95_ms"] = latencies[math.ceil(0.95 * len(latencies)) - 1]
    if "input_tokens" in samples[0]:
        tokens = sum(sample["input_tokens"] for sample in samples)
        result["input_tokens_per_s"] = round(tokens / seconds, 3)
        if usd_per_hour is not None:
            result["usd_per_1m_input_tokens_at_warm_rate"] = round(
                usd_per_hour / 3600 * seconds * 1_000_000 / tokens, 6
            )
    elif usd_per_hour is not None:
        result["usd_per_1k_embeddings_at_warm_rate"] = round(
            usd_per_hour / 3600 * seconds * 1000 / count, 6
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--local", action="store_true", help="use the real model in this process")
    target.add_argument("--endpoint", help="Runpod queue endpoint ID")
    parser.add_argument("--warm-requests", type=int, default=0, help="timed jobs per benchmark case")
    parser.add_argument("--usd-per-hour", type=float, help="verified rate for the endpoint's GPU")
    args = parser.parse_args()
    if args.warm_requests < 0:
        parser.error("--warm-requests must be nonnegative")
    if args.usd_per_hour is not None and (
        not args.endpoint or not math.isfinite(args.usd_per_hour) or args.usd_per_hour <= 0
    ):
        parser.error("--usd-per-hour requires --endpoint and a positive finite rate")

    tests = {case["name"]: case["input"] for case in json.loads(HUB_TESTS.read_text())["tests"]}
    if args.local:
        from handler import Clipstral

        worker = Clipstral()

        def call(payload):
            try:
                return {"status": "COMPLETED", "output": worker.handle({"input": payload})}
            except ValueError:
                return {"status": "FAILED"}
    else:
        call = remote_caller(args.endpoint)

    rows = []
    semantic_checks = smoke(call, tests, rows)
    results = {}
    if args.warm_requests:
        for name, payload in benchmark_cases(tests).items():
            for _ in range(3):
                collect(call, name + "_warmup", payload, rows)
            offset = len(rows)
            for _ in range(args.warm_requests):
                collect(call, name, payload, rows)
            results[name] = summarize(rows[offset:], args.usd_per_hour)

    print(json.dumps({"semantic_checks": semantic_checks, "benchmark": results,
                      "samples": rows}, indent=2))


if __name__ == "__main__":
    main()
