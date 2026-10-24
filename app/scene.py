"""Scene probing and settings. No GPU here: the server process imports this and must hold no VRAM.

The converter has no Stash settings of its own: stash-vr passes each scene's stream url and
duration with every request (see server.scene_details)."""

import json
import os
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache

SEGMENT_SECONDS = 2
MAX_SIDE = int(os.environ.get("MAX_SIDE", "1920"))  # per eye; keeps SBS within h264 limits


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


@dataclass(frozen=True)
class Params:
    strength: float = 0.6       # max eye-to-eye shift, % of frame width
    convergence: float = 0.9    # depth quantile that sits at the screen plane
    ema: float = 0.5            # weight of the newest depth map (1.0 = no smoothing)
    cut_threshold: float = 18.0  # mean abs luma change (0-255) that counts as a shot cut
    presmooth_cells: int = 3    # blur radius on the depth grid, before splatting
    smooth_px: int = 2          # horizontal blur radius on the shift, after splatting
    # "half": each eye squeezed to half width in a normal-width frame, which HereSphere's plain "sbs"
    # expects and un-squeezes itself. "full": each eye at full width (2x wide frame), sharper, but
    # HereSphere then needs Aspect Ratio set to Standard by hand.
    layout: str = "half"

    def __post_init__(self):
        if self.layout not in ("half", "full"):
            raise ValueError(f"layout must be half or full, not {self.layout!r}")

    @property
    def frame_width_factor(self):
        return 1 if self.layout == "half" else 2

    def key(self):
        return (f"s{self.strength}_c{self.convergence}_e{self.ema}_p{self.presmooth_cells}_b{self.smooth_px}"
                f"_{self.layout}")


@dataclass(frozen=True)
class Scene:
    id: str
    url: str
    duration: float
    width: int          # per eye, after any downscale
    height: int
    fps: str            # ffmpeg rational, e.g. "30000/1001"
    fps_float: float
    matrix: str         # "bt709" or "bt601"

    @property
    def segments(self):
        return max(1, -(-int(self.duration * 1000) // (SEGMENT_SECONDS * 1000)))


def _rate(s):
    n, _, d = s.partition("/")
    return float(n) / float(d or 1)


@lru_cache(maxsize=64)
def get_scene(scene_id: str, url: str, duration: float) -> Scene:
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,avg_frame_rate,color_space,sample_aspect_ratio", "-of", "json", url],
        capture_output=True, check=True, timeout=30).stdout)["streams"][0]

    fps = probe["r_frame_rate"]
    if _rate(fps) > 120 or _rate(fps) <= 0:
        fps = probe["avg_frame_rate"]
    # Square pixels (the warp shifts in pixels, and the headset shows pixels square), then fit
    w, h = float(probe["width"]), float(probe["height"])
    sar = probe.get("sample_aspect_ratio", "1:1").replace(":", "/")
    if sar not in ("0/1", "1/1", "N/A"):
        w *= _rate(sar)
    scale = min(1.0, MAX_SIDE / w, MAX_SIDE / h)
    w, h = round(w * scale), round(h * scale)
    w, h = w - w % 4, h - h % 2  # /4: a half-width eye still has whole chroma columns
    cs = probe.get("color_space", "")
    matrix = "bt601" if cs in ("smpte170m", "bt470bg") or (cs in ("", "unknown") and h <= 576) else "bt709"
    return Scene(scene_id, url, duration, w, h, fps, _rate(fps), matrix)
