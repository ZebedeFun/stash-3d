"""Optional AI upscaling of small sources before depth, with NVIDIA's RTX Video Super Resolution.

Runs in the GPU worker only. nvidia-vfx is not in the default image (see the Dockerfile's
WITH_UPSCALE); without it, or if the effect fails to load, frames are upscaled bicubic instead so
playback still works at the size the playlist was planned for.
"""

import torch
import torch.nn.functional as F

from scene import log

_effects = {}       # (out_w, out_h, quality) -> loaded VideoSuperRes, kept across seeks
_unavailable = None  # why nvvfx can't be used, once we know


def _effect(out_w, out_h, quality):
    global _unavailable
    key = (out_w, out_h, quality)
    if key in _effects:
        return _effects[key]
    if _unavailable:
        return None
    try:
        import nvvfx

        fx = nvvfx.VideoSuperRes(quality=nvvfx.QualityLevel[quality], device=torch.cuda.current_device())
        fx.output_width, fx.output_height = out_w, out_h
        fx.load()
    except Exception as e:
        _unavailable = repr(e)
        log(f"RTX upscaling unavailable, using bicubic: {_unavailable}")
        return None
    for old in _effects.values():
        old.close()
    _effects.clear()
    _effects[key] = fx
    log(f"RTX upscaling loaded: {quality} to {out_w}x{out_h}")
    return fx


class Upscaler:
    def __init__(self, out_w, out_h, quality):
        self.w, self.h, self.quality = out_w, out_h, quality
        self.fx = _effect(out_w, out_h, quality)

    @torch.inference_mode()
    def __call__(self, rgb: torch.Tensor) -> torch.Tensor:
        """(1, 3, h, w) float RGB in [0, 1] -> (1, 3, out_h, out_w)."""
        if self.fx is None:
            return F.interpolate(rgb, size=(self.h, self.w), mode="bicubic", align_corners=False).clamp_(0, 1)
        stream = torch.cuda.current_stream().cuda_stream
        out = self.fx.run(rgb[0].float().contiguous(), non_blocking=True, stream_ptr=stream)
        # The output buffer belongs to the effect and is overwritten by the next run
        return torch.from_dlpack(out.image).clone().unsqueeze(0)
