"""The GPU lives in a worker process, so all of its VRAM (CUDA context included) can be handed back.

The worker loads the model when started, runs one conversion at a time, and exits
after GPU_IDLE_RELEASE_SECONDS with nothing to do, or when asked to (POST /free).
The server process never touches CUDA.
"""

import multiprocessing as mp
import os
import queue
import threading
import time
from pathlib import Path

from scene import log

IDLE_RELEASE = float(os.environ.get("GPU_IDLE_RELEASE_SECONDS", "60"))
WORKER_GONE = "GPU worker exited"
_ctx = mp.get_context("spawn")


class _Shared:
    def __init__(self):
        v = lambda t, x=0: _ctx.Value(t, x, lock=False)
        self.ready = v("b")
        self.stop_id = v("q")     # every run with id <= this should stop
        self.done_id = v("q")     # newest run that has finished
        self.pos_id = v("q")      # run the position fields describe
        self.pos_seg = v("q")
        self.want_seg = v("q")
        self.fps = v("d", 0.0)
        self.gpu_ms = v("d", 0.0)
        self.error_id = v("q")
        self.error = _ctx.Array("c", 2048, lock=False)


# ---- worker process -----------------------------------------------------------

def _warm_up():
    import torch

    from comfy import free_comfyui
    from scene import Params
    from stereo import StereoConverter

    while True:
        t0 = time.monotonic()
        try:
            conv = StereoConverter(1920, 1080, Params())
            frame = torch.full((1920 * 1080 * 3 // 2,), 128, dtype=torch.uint8, device="cuda")
            for _ in range(3):
                conv.process(frame)
            torch.cuda.synchronize()
            log(f"GPU worker ready in {time.monotonic() - t0:.1f}s on {torch.cuda.get_device_name()}")
            return
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if free_comfyui(log):
                time.sleep(3)
            else:
                log("not enough VRAM to start; retrying in 30s")
                time.sleep(30)


def _worker_main(cmd_q, sh: _Shared):
    import torch

    from pipeline import Job

    torch.backends.cudnn.benchmark = True
    _warm_up()
    sh.ready.value = 1
    while True:
        try:
            cmd = cmd_q.get(timeout=IDLE_RELEASE)
        except queue.Empty:
            if not cmd_q.empty():
                continue
            log(f"GPU idle for {IDLE_RELEASE:.0f}s, releasing VRAM")
            return
        if cmd is None:
            log("GPU release requested")
            return
        run_id, scene, params, start_seg, out_dir = cmd
        if sh.stop_id.value >= run_id:
            sh.done_id.value = run_id
            continue
        job = Job(scene, params, start_seg, Path(out_dir))
        while True:
            if sh.stop_id.value >= run_id:
                job.stop()
            job.want(sh.want_seg.value)
            sh.pos_seg.value, sh.pos_id.value = job.position_seg(), run_id
            sh.fps.value = job.fps()
            sh.gpu_ms.value = job.gpu_ms / job.frames if job.frames else 0.0
            if job.done:
                break
            time.sleep(0.02)
        if job.error:
            sh.error.value = job.error.encode()[:2000]
            sh.error_id.value = run_id
        sh.done_id.value = run_id


# ---- server side --------------------------------------------------------------

class RunHandle:
    """What the server holds for a run that executes in the worker."""

    def __init__(self, gpu, run_id, scene, params, start_seg, out_dir: Path):
        self.gpu, self.id, self.scene, self.start_seg, self.out_dir = gpu, run_id, scene, start_seg, out_dir
        self.key = (scene.id, params.key())

    def _mine(self):
        return self.gpu.sh.pos_id.value == self.id

    def position_seg(self):
        return self.gpu.sh.pos_seg.value if self._mine() else self.start_seg

    @property
    def want_seg(self):
        return self.gpu.sh.want_seg.value

    def want(self, seg):
        sh = self.gpu.sh
        sh.want_seg.value = max(sh.want_seg.value, seg)

    def stop(self):
        sh = self.gpu.sh
        sh.stop_id.value = max(sh.stop_id.value, self.id)

    @property
    def done(self):
        return self.gpu.sh.done_id.value >= self.id or not self.gpu.alive()

    @property
    def error(self):
        sh = self.gpu.sh
        if sh.error_id.value == self.id:
            return sh.error.value.decode(errors="replace")
        if sh.done_id.value < self.id and not self.gpu.alive():
            return WORKER_GONE
        return None

    def fps(self):
        return self.gpu.sh.fps.value if self._mine() else 0.0

    def gpu_ms(self):
        return self.gpu.sh.gpu_ms.value if self._mine() else 0.0


class GpuWorker:
    def __init__(self):
        self.sh = _Shared()
        self.proc = None
        self.cmd_q = None
        self.next_id = 0
        self.lock = threading.Lock()

    def alive(self):
        return self.proc is not None and self.proc.is_alive()

    def state(self):
        if not self.alive():
            return "released"
        return "ready" if self.sh.ready.value else "starting"

    def ensure_started(self):
        with self.lock:
            if self.alive():
                return
            self.sh.ready.value = 0
            self.cmd_q = _ctx.Queue()
            self.proc = _ctx.Process(target=_worker_main, args=(self.cmd_q, self.sh), daemon=True, name="gpu")
            self.proc.start()
            log("GPU worker starting")

    def start_run(self, scene, params, start_seg, out_dir: Path) -> RunHandle:
        self.ensure_started()
        with self.lock:
            self.next_id += 1
            self.sh.want_seg.value = start_seg
            self.cmd_q.put((self.next_id, scene, params, start_seg, str(out_dir)))
            return RunHandle(self, self.next_id, scene, params, start_seg, out_dir)

    def release(self) -> bool:
        with self.lock:
            if not self.alive():
                return False
            self.sh.stop_id.value = self.next_id
            self.cmd_q.put(None)
            self.proc.join(15)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(5)
            return True
