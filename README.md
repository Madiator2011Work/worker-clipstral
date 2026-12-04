# Clipstral on Runpod
[![Runpod](https://api.runpod.io/badge/Madiator2011Work/worker-clipstral)](https://console.runpod.io/hub/listing/Madiator2011Work/worker-clipstral)

Search across photos, short videos, and multilingual text with Mistral’s Clipstral. The model turns each input into a 1,024-dimensional embedding so you can rank related items by similarity. [Mistral model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)

## What you can build

- **Search a photo library with words.** Try “a lighthouse on a rocky coast” to find matching photos.
- **Find relevant clips.** Index short clips and retrieve them with a text query.
- **Organize a visual collection.** Find similar images or group near-duplicates before reviewing them.

## Try it on Runpod

1. Open the Clipstral listing in Runpod Hub and choose **Deploy**. The default configuration uses one RTX 4090. [Runpod Hub](https://console.runpod.io/hub?tabSelected=serverless)
2. Open your endpoint’s **Requests** tab, paste the example below, and select **Run**. Your first request may take longer while the worker starts. [Runpod console quickstart](https://docs.runpod.io/serverless/quickstart#step-9-test-your-endpoint)

```json
{
  "input": {
    "modality": "text",
    "items": [
      "A lighthouse on a rocky coast.",
      "Un phare sur une côte rocheuse."
    ]
  }
}
```

When the job completes, `output.embeddings` contains two vectors in the same order as the input. The vectors have unit length, so you can use their dot product as cosine similarity. [Send requests from your app](https://docs.runpod.io/serverless/endpoints/send-requests)

## Embed your own content

Choose a modality for each request.

| Content | What to put in `items` |
| --- | --- |
| Text (`text`) | 1–8 nonblank strings, up to 1,024 tokens including special tokens and 16,000 characters each. |
| Images (`image`) | 1–4 JPEG or PNG images encoded as base64 strings. |
| Video (`video`) | One array of 1–16 frames inside `items`, with frames in order and at the same dimensions. For a short clip, sample up to 16 evenly spaced frames and encode each as a base64 JPEG or PNG. |

Each image or frame can be up to 1 MiB and 4,096 pixels on either side. Send only the base64 data, up to 8,000,000 characters total per request. To build text-to-image search, embed your photos once, then embed each search query and rank the photos by cosine similarity.
