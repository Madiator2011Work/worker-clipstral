FROM python:3.13-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# PyTorch's CUDA wheels bring the CUDA user-space libraries. The host supplies the driver.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 \
    torch==2.11.0 torchvision==0.26.0
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check

FROM runtime AS weights
COPY download_model.py handler.py ./
# Bake the exact upstream code and weights into the image so workers can load offline.
RUN python download_model.py

FROM runtime
ENV HF_HUB_OFFLINE=1 HF_HOME=/tmp/clipstral-hf RUNPOD_LOG_LEVEL=INFO
COPY --from=weights /opt/model /opt/model
COPY handler.py .
CMD ["python", "-u", "handler.py"]
