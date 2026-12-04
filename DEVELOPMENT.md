# Developing the Clipstral worker

The worker serves Mistral’s Clipstral model at revision `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff`. The image includes the pinned weights, and each worker loads them once when it starts. [Pinned model snapshot](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/tree/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff)

## Build and stage the worker

Set `IMAGE` to a registry image reference with a release tag, then build for Linux x86-64 and record the digest.

```sh
docker buildx build --platform linux/amd64 --tag "$IMAGE" --push .
```

Create a queue-based Serverless endpoint using the image digest. The tested starting configuration uses one RTX 4090, a minimum CUDA version of 13.0, a 30 GB container disk, zero active workers, and one maximum worker. A 15-second idle timeout and a 300-second execution timeout were used for the initial staging test. The bundled snapshot loads offline and requires no volume or Hugging Face token at runtime. [Runpod endpoint settings](https://docs.runpod.io/serverless/endpoints/endpoint-configurations)

## Test an endpoint

Set `RUNPOD_API_KEY` and `ENDPOINT_ID` in your environment. Send a text embedding request and check that the job completes.

```sh
curl -fsS "https://api.runpod.ai/v2/$ENDPOINT_ID/runsync" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  --data '{"input":{"modality":"text","items":["A lighthouse on a rocky coast."]}}'
```

If the response shows that the job is in queue or in progress, use its job ID to retrieve the result. The response includes the embeddings, model revision, and timing metrics. [Queue API operations](https://docs.runpod.io/serverless/endpoints/operation-reference)

```sh
python3 probe.py --endpoint "$ENDPOINT_ID"
```

The probe checks shape, normalization, multilingual and cross-modal ranking, rejection of malformed media, and recovery on the next valid request. See the [README](README.md) for accepted media and request limits.

## Publish to the Hub

The [Hub listing metadata](.runpod/hub.json) sets the default hardware and the [Hub test file](.runpod/tests.json) defines the text, image, and video smoke inputs. Publish an approved GitHub release from the intended organization-owned repository. After the Hub indexes the release, check the build and smoke results before promoting the listing. [Runpod Hub publishing guide](https://docs.runpod.io/hub/publishing-guide)
