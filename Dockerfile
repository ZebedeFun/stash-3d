FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

LABEL org.opencontainers.image.title="stash-3d" \
      org.opencontainers.image.description="On-the-fly 2D to side-by-side 3D for Stash scenes, served to HereSphere via Stash-VR" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir transformers==4.46.3

# Bake the depth model (Depth Anything V2 Small, Apache-2.0) into the image
ENV HF_HOME=/models
RUN python -c "from transformers import AutoModelForDepthEstimation as M; M.from_pretrained('depth-anything/Depth-Anything-V2-Small-hf')"
ENV HF_HUB_OFFLINE=1

ENV NVIDIA_DRIVER_CAPABILITIES=compute,video,utility
COPY app /app
WORKDIR /app
EXPOSE 9669
CMD ["python", "-u", "server.py"]
