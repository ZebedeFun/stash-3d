"""Ask a locally running ComfyUI to unload its models when the converter is short of VRAM.

Only when ComfyUI's queue is empty: an idle ComfyUI that still has models loaded
loses nothing but the reload time; a running job is never interrupted.
"""

import json
import os
import urllib.request

import torch

COMFYUI_URL = os.environ.get("COMFYUI_URL", "http://host.docker.internal:8188").rstrip("/")
MIN_FREE_BYTES = int(float(os.environ.get("MIN_FREE_VRAM_GB", "1")) * 1e9)


def free_comfyui(log) -> bool:
    """True if ComfyUI was idle and agreed to unload; False if busy, absent or disabled."""
    if not COMFYUI_URL:
        return False
    try:
        with urllib.request.urlopen(f"{COMFYUI_URL}/queue", timeout=3) as r:
            q = json.load(r)
        if q.get("queue_running") or q.get("queue_pending"):
            log("VRAM short, but ComfyUI is busy; leaving it alone")
            return False
        req = urllib.request.Request(
            f"{COMFYUI_URL}/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=10).close()
        log("VRAM short: asked idle ComfyUI to unload its models")
        return True
    except OSError:
        return False  # not running


def ensure_headroom(log):
    """Before a run: make room for NVENC and per-run buffers if the card is nearly full."""
    free, _ = torch.cuda.mem_get_info()
    if free < MIN_FREE_BYTES:
        log(f"only {free / 1e9:.2f} GB VRAM free")
        if free_comfyui(log):
            torch.cuda.synchronize()
