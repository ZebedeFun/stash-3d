"""2D -> side-by-side 3D for one frame at a time, on the GPU.

Depth Anything V2 Small gives relative inverse depth (bigger = nearer). That is
normalised, smoothed over time, and turned into a per-pixel horizontal shift.
Each eye is built by forward-splatting the shift into the eye's own view
(nearest pixel wins), filling the gaps behind foreground edges from the
background side, then sampling the source picture with that shift.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForDepthEstimation

from scene import Params

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
GRID_WIDTH = 518  # what the model was trained at; must be a multiple of 14

# (Kr, Kb) for limited-range Y'CbCr
MATRICES = {"bt709": (0.2126, 0.0722), "bt601": (0.299, 0.114)}

_model = None


def load_model(device="cuda"):
    global _model
    if _model is None:
        _model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(device).eval().half()
    return _model


class StereoConverter:
    def __init__(self, width, height, params: Params, matrix="bt709", device="cuda", in_size=None):
        """width x height is each eye's size. in_size is the decoded frame's, when an upscale sits between."""
        assert width % 2 == 0 and height % 2 == 0, "yuv420p needs even dimensions"
        self.w, self.h, self.p, self.dev = width, height, params, device
        self.in_w, self.in_h = in_size or (width, height)
        self.upscaler = None
        if (self.in_w, self.in_h) != (width, height):
            from upscale import Upscaler
            self.upscaler = Upscaler(width, height, params.upscale)
        self.kr, self.kb = MATRICES.get(matrix, MATRICES["bt709"])
        self.kg = 1.0 - self.kr - self.kb
        self.model = load_model(device)

        self.gw = GRID_WIDTH
        self.gh = max(14, round(GRID_WIDTH * height / width / 14) * 14)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        self.xs = torch.arange(width, device=device, dtype=torch.float32).expand(height, width)
        self.idx = torch.arange(width, device=device).expand(height, width)
        gy = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height * 2 - 1
        self.gy = gy.view(height, 1).expand(height, width)
        self.signs = (1.0, -1.0)  # left eye, right eye

        self.y_size = self.in_w * self.in_h
        self.c_size = self.y_size // 4
        self.prev_depth = None
        self.prev_luma = None

    # ---- colour -------------------------------------------------------------

    def yuv_to_rgb(self, buf: torch.Tensor):
        w, h = self.in_w, self.in_h
        y = buf[: self.y_size].view(1, 1, h, w).float()
        u = buf[self.y_size : self.y_size + self.c_size].view(1, 1, h // 2, w // 2).float()
        v = buf[self.y_size + self.c_size :].view(1, 1, h // 2, w // 2).float()
        u = F.interpolate(u, size=(h, w), mode="bilinear", align_corners=False)
        v = F.interpolate(v, size=(h, w), mode="bilinear", align_corners=False)
        yl = (y - 16) / 219
        cb = (u - 128) / 224
        cr = (v - 128) / 224
        r = yl + 2 * (1 - self.kr) * cr
        b = yl + 2 * (1 - self.kb) * cb
        g = (yl - self.kr * r - self.kb * b) / self.kg
        return torch.cat([r, g, b], 1).clamp_(0, 1), y

    def rgb_to_yuv(self, rgb: torch.Tensor):
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        yl = self.kr * r + self.kg * g + self.kb * b
        cb = (b - yl) / (2 * (1 - self.kb))
        cr = (r - yl) / (2 * (1 - self.kr))
        y = 16 + 219 * yl
        u = 128 + 224 * F.avg_pool2d(cb, 2)
        v = 128 + 224 * F.avg_pool2d(cr, 2)
        out = torch.cat([y.flatten(), u.flatten(), v.flatten()])
        return out.round_().clamp_(0, 255).to(torch.uint8)

    # ---- depth --------------------------------------------------------------

    @torch.inference_mode()
    def depth(self, rgb: torch.Tensor, luma: torch.Tensor):
        x = F.interpolate(rgb, size=(self.gh, self.gw), mode="bilinear", align_corners=False, antialias=True)
        x = ((x - self.mean) / self.std).half()
        d = self.model(pixel_values=x).predicted_depth
        d = F.interpolate(d.unsqueeze(1).float(), size=(self.gh, self.gw), mode="bilinear", align_corners=False)[0, 0]

        lo, hi = torch.quantile(d.flatten(), torch.tensor([0.02, 0.98], device=self.dev))
        d = ((d - lo) / (hi - lo).clamp_min(1e-6)).clamp_(0, 1)

        small = F.interpolate(luma, size=(self.gh, self.gw), mode="area")
        cut = self.prev_luma is None or (small - self.prev_luma).abs().mean().item() > self.p.cut_threshold
        self.prev_luma = small
        if not cut:
            d = self.p.ema * d + (1 - self.p.ema) * self.prev_depth
        self.prev_depth = d

        r = self.p.presmooth_cells
        if r > 0:
            d = F.avg_pool2d(F.pad(d[None, None], (r, r, r, r), mode="replicate"), 2 * r + 1, stride=1)[0, 0]
        return d

    # ---- warp ---------------------------------------------------------------

    def _splat(self, shift: torch.Tensor, sign: float):
        """Forward-splat the per-pixel shift into one eye's view; nearest (largest shift) wins."""
        w = self.w
        t = self.xs + sign * shift / 2
        t0 = torch.floor(t)
        ht = torch.full_like(shift, -1e9)
        for ti in (t0, t0 + 1):
            ok = (ti >= 0) & (ti < w)
            ht.scatter_reduce_(1, ti.clamp(0, w - 1).long(), torch.where(ok, shift, -1e9), reduce="amax")

        hit = ht > -1e8
        left = torch.where(hit, self.idx, -1).cummax(dim=1).values
        right = torch.where(hit, self.idx, w).flip(1).cummin(dim=1).values.flip(1)
        lv = torch.where(left >= 0, ht.gather(1, left.clamp(0, w - 1)), float("inf"))
        rv = torch.where(right < w, ht.gather(1, right.clamp(0, w - 1)), float("inf"))
        # A gap is de-occluded background, so it takes the further (smaller shift) neighbour.
        fill = torch.minimum(lv, rv)
        fill = torch.where(torch.isinf(fill), torch.zeros_like(fill), fill)
        ht = torch.where(hit, ht, fill)

        r = self.p.smooth_px
        if r > 0:
            ht = F.avg_pool1d(F.pad(ht.unsqueeze(1), (r, r), mode="replicate"), 2 * r + 1, stride=1).squeeze(1)
        return ht

    @torch.inference_mode()
    def process(self, frame: torch.Tensor) -> torch.Tensor:
        """yuv420p bytes (uint8 tensor on device) -> side-by-side yuv420p bytes, 2x width."""
        rgb, luma = self.yuv_to_rgb(frame)
        if self.upscaler:
            rgb = self.upscaler(rgb)
        d = self.depth(rgb, luma)

        screen = torch.quantile(d.flatten(), self.p.convergence)
        span_px = self.p.strength / 100 * self.w
        shift = F.interpolate(((d - screen) * span_px)[None, None], size=(self.h, self.w),
                              mode="bilinear", align_corners=False)[0, 0]

        grids = []
        for sign in self.signs:
            ht = self._splat(shift, sign)
            gx = (self.xs - sign * ht / 2 + 0.5) / self.w * 2 - 1
            grids.append(torch.stack([gx, self.gy], -1))
        eyes = F.grid_sample(rgb.expand(2, -1, -1, -1), torch.stack(grids), mode="bilinear",
                             padding_mode="border", align_corners=False)
        if self.p.layout == "half":
            eyes = F.avg_pool2d(eyes, kernel_size=(1, 2))
        sbs = torch.cat([eyes[0:1], eyes[1:2]], dim=3)
        return self.rgb_to_yuv(sbs)
