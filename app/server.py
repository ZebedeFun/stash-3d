"""On-demand HLS of side-by-side 3D for Stash scenes.

GET  /scene/{id}/3d.m3u8   VOD playlist covering the whole scene
GET  /scene/{id}/3d/{n}.ts segment n, converted on first request
GET  /prepare/{id}         start the GPU worker and probe the scene ahead of playback
POST /free                 stop any run and hand all VRAM back now
GET  /health               current run and GPU state
GET  /settings             what stash-vr needs to label the stream: MAX_SIDE and the upscale rule

Optional query string on playlist and segments: strength=<% of width>, convergence=<0..1>,
layout=<half|full>, upscale=<off|ULTRA|...>.

Scene requests must come through stash-vr, which adds X-Stash-Stream-Url and X-Stash-Duration.
The converter fetches whatever stream url it is given, so keep it on a private network that only
stash-vr can reach. This process never touches CUDA; the GPU work runs in gpu.py's worker.
"""

import json
import os
import re
import shutil
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from gpu import WORKER_GONE, GpuWorker
from scene import (MAX_SIDE, SEGMENT_SECONDS, UPSCALE_MAX, UPSCALE_MIN, Params, Scene, get_scene,
                   log)

CACHE = Path(os.environ.get("CACHE_DIR", "/cache"))
CACHE_MAX_BYTES = float(os.environ.get("CACHE_MAX_GB", "20")) * 1e9
CACHE_MAX_AGE = float(os.environ.get("CACHE_MAX_AGE_HOURS", "24")) * 3600
PORT = int(os.environ.get("PORT", "9669"))
IDLE_SECONDS = 120
SWEEP_SECONDS = 60
SEGMENT_WAIT = 60
def _upscale(value: str):
    value = value.strip()
    return "off" if value.lower() in ("", "off", "0", "false", "no") else value.upper()


DEFAULTS = Params(
    strength=float(os.environ.get("STRENGTH", "0.8")),
    convergence=float(os.environ.get("CONVERGENCE", "0.8")),
    layout=os.environ.get("SBS_LAYOUT", "half"),
    upscale=_upscale(os.environ.get("UPSCALE", "off")),
)

PLAYLIST = re.compile(r"^/scene/(\d+)/3d\.m3u8$")
SEGMENT = re.compile(r"^/scene/(\d+)/3d/(\d+)\.ts$")
PREPARE = re.compile(r"^/prepare/(\d+)$")

# Created under __main__ only: the spawned GPU worker re-imports this module and must not get a
# sweeper or an idle timer of its own.
GPU: GpuWorker = None
RUNS = None


class Runs:
    """At most one conversion run at a time: one GPU, one viewer."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = None
        self.last_request = time.monotonic()
        threading.Thread(target=self._reap, daemon=True).start()

    def _reap(self):
        last_sweep = 0.0
        while True:
            time.sleep(10)
            with self.lock:
                if self.active and not self.active.done and time.monotonic() - self.last_request > IDLE_SECONDS:
                    log("idle, stopping run")
                    self.active.stop()
                keep = self.active.out_dir if self.active and not self.active.done else None
            if time.monotonic() - last_sweep > SWEEP_SECONDS:
                last_sweep = time.monotonic()
                try:
                    sweep_cache(keep)
                except OSError as e:
                    log(f"cache sweep failed: {e!r}")

    def free(self) -> bool:
        with self.lock:
            if self.active and not self.active.done:
                self.active.stop()
            return GPU.release()

    def segment(self, scene: Scene, params, n) -> Path:
        self.last_request = time.monotonic()
        scene_id = scene.id
        if not 0 <= n < scene.segments:
            raise KeyError(f"segment {n} out of range")
        out = CACHE / f"{scene_id}_{params.key()}"
        path = out / f"{n}.ts"

        for attempt in range(2):
            with self.lock:
                job = self.active
                same = job is not None and job.key == (scene_id, params.key()) and not job.done
                if same:
                    job.want(n)
                if path.exists():
                    os.utime(out)  # the sweeper ages scenes by last use
                    return path
                if not (same and job.start_seg <= n <= job.position_seg() + 2):
                    if job and not job.done:
                        job.stop()
                    job = self.active = GPU.start_run(scene, params, n, out)

            t0 = time.monotonic()
            while not path.exists():
                if job.done:
                    break
                if time.monotonic() - t0 > SEGMENT_WAIT:
                    raise TimeoutError(f"segment {n} not ready after {SEGMENT_WAIT}s")
                time.sleep(0.03)
            if path.exists():
                if n == job.start_seg:
                    log(f"  first segment {n} ready in {time.monotonic() - t0:.2f}s")
                return path
            # The worker can exit on its idle timer just as a run is queued; one fresh try covers that.
            if job.error != WORKER_GONE:
                break
            log("GPU worker was gone; retrying the run")
        raise RuntimeError(job.error or f"run ended before segment {n}")

    def status(self):
        j = self.active
        run = None
        if j:
            run = {"scene": j.scene.id, "start_seg": j.start_seg, "position_seg": j.position_seg(),
                   "want_seg": j.want_seg, "fps": round(j.fps(), 1), "done": j.done, "error": j.error,
                   "gpu_ms_per_frame": round(j.gpu_ms(), 2)}
        return {"gpu": GPU.state(), "run": run}


def _dir_bytes(d: Path):
    total = 0
    for f in d.iterdir():
        try:
            total += f.stat().st_size
        except FileNotFoundError:
            pass
    return total


def sweep_cache(keep: Path | None):
    """Delete whole scene caches: any unused for CACHE_MAX_AGE, then oldest first while over CACHE_MAX_BYTES."""
    dirs = [d for d in CACHE.iterdir() if d.is_dir()]
    sizes = {d: _dir_bytes(d) for d in dirs}
    total = sum(sizes.values())
    now = time.time()
    for d in sorted(dirs, key=lambda d: d.stat().st_mtime):
        if d == keep:
            continue
        age = now - d.stat().st_mtime
        if age > CACHE_MAX_AGE or total > CACHE_MAX_BYTES:
            shutil.rmtree(d, ignore_errors=True)
            total -= sizes[d]
            log(f"cache: removed {d.name} ({sizes[d] / 1e9:.2f} GB, unused {age / 3600:.1f} h); "
                f"now {total / 1e9:.2f} GB")


def playlist(scene: Scene, query):
    qs = f"?{query}" if query else ""
    lines = ["#EXTM3U", "#EXT-X-VERSION:3", f"#EXT-X-TARGETDURATION:{SEGMENT_SECONDS}",
             "#EXT-X-MEDIA-SEQUENCE:0", "#EXT-X-PLAYLIST-TYPE:VOD", "#EXT-X-INDEPENDENT-SEGMENTS"]
    for n in range(scene.segments):
        length = min(SEGMENT_SECONDS, scene.duration - n * SEGMENT_SECONDS)
        lines += [f"#EXTINF:{length:.6f},", f"3d/{n}.ts{qs}"]
    lines.append("#EXT-X-ENDLIST")
    return ("\n".join(lines) + "\n").encode()


def prepare(scene_id, url, duration):
    GPU.ensure_started()
    try:
        get_scene(scene_id, url, duration)
    except Exception as e:
        log(f"prepare {scene_id}: {e!r}")


class BadRequest(Exception):
    pass


def scene_details(headers):
    url = headers.get("X-Stash-Stream-Url")
    duration = headers.get("X-Stash-Duration")
    if not url or not duration:
        raise BadRequest("scene requests must come through stash-vr (missing X-Stash-* headers)")
    return url, float(duration)


def params_from(query):
    q = parse_qs(query)
    p = DEFAULTS
    if "strength" in q:
        p = replace(p, strength=float(q["strength"][0]))
    if "convergence" in q:
        p = replace(p, convergence=float(q["convergence"][0]))
    if "layout" in q:
        p = replace(p, layout=q["layout"][0])
    if "upscale" in q:
        p = replace(p, upscale=_upscale(q["upscale"][0]))
    return p


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body: bytes, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        if urlparse(self.path).path == "/free":
            released = RUNS.free()
            log(f"/free: {'VRAM released' if released else 'GPU was already released'}")
            return self._json({"released": released, "gpu": GPU.state()})
        self._send(404, b"not found\n", "text/plain")

    def do_GET(self):
        url = urlparse(self.path)
        try:
            if m := PLAYLIST.match(url.path):
                GPU.ensure_started()
                scene = get_scene(m[1], *scene_details(self.headers))
                out_w, out_h = scene.output_size(params_from(url.query))
                upscaled = f" -> {out_w}x{out_h}" if (out_w, out_h) != (scene.width, scene.height) else ""
                log(f"playlist scene={scene.id} {scene.width}x{scene.height}{upscaled}@{scene.fps_float:.3f} "
                    f"({scene.segments} segments)")
                return self._send(200, playlist(scene, url.query), "application/vnd.apple.mpegurl")
            if m := SEGMENT.match(url.path):
                scene = get_scene(m[1], *scene_details(self.headers))
                path = RUNS.segment(scene, params_from(url.query), int(m[2]))
                return self._send(200, path.read_bytes(), "video/mp2t")
            if m := PREPARE.match(url.path):
                threading.Thread(target=prepare, args=(m[1], *scene_details(self.headers)), daemon=True).start()
                return self._json({"gpu": GPU.state()}, 202)
            if url.path == "/health":
                return self._json(RUNS.status())
            if url.path == "/settings":
                return self._json({"max_side": MAX_SIDE, "upscale": DEFAULTS.upscale,
                                   "upscale_min": UPSCALE_MIN, "upscale_max": UPSCALE_MAX})
            self._send(404, b"not found\n", "text/plain")
        except BadRequest as e:
            self._send(400, f"{e}\n".encode(), "text/plain")
        except KeyError as e:
            self._send(404, f"{e}\n".encode(), "text/plain")
        except Exception as e:
            log(f"error on {url.path}: {e!r}")
            self._send(500, f"{e!r}\n".encode(), "text/plain")


if __name__ == "__main__":
    GPU = GpuWorker()
    RUNS = Runs()
    CACHE.mkdir(parents=True, exist_ok=True)
    log(f"listening on :{PORT}; GPU worker starts on first use and releases after "
        f"{os.environ.get('GPU_IDLE_RELEASE_SECONDS', '60')}s idle")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
