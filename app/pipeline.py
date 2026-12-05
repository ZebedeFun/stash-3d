"""One conversion run, executed in the GPU worker: decode from a start segment, convert, encode HLS segments."""

import os
import queue
import subprocess
import threading
import time
from pathlib import Path

import torch

from comfy import ensure_headroom, free_comfyui
from scene import SEGMENT_SECONDS, Params, Scene, log
from stereo import StereoConverter

AHEAD_SEGMENTS = 15          # how far a run may get ahead of the newest request
ENCODER = os.environ.get("ENCODER", "h264_nvenc")


def _read_exact(f, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = f.readinto(view[got:])
        if not r:
            return None
        got += r
    return buf


class Job:
    def __init__(self, scene: Scene, params: Params, start_seg: int, out_dir: Path):
        self.scene, self.params, self.start_seg, self.out_dir = scene, params, start_seg, out_dir
        self.key = (scene.id, params.key())
        self.start_time = start_seg * SEGMENT_SECONDS
        self.frames = 0
        self.want_seg = start_seg
        self.error = None
        self.done = False
        self.started = time.monotonic()
        self.gpu_ms = 0.0
        self._stop = threading.Event()
        self._procs = []
        out_dir.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._run, daemon=True, name=f"job-{scene.id}-{start_seg}").start()

    def position_seg(self):
        return int((self.start_time + self.frames / self.scene.fps_float) // SEGMENT_SECONDS)

    def want(self, seg):
        self.want_seg = max(self.want_seg, seg)

    def stop(self):
        self._stop.set()
        for p in self._procs:
            if p.poll() is None:
                p.kill()

    def fps(self):
        elapsed = time.monotonic() - self.started
        return self.frames / elapsed if elapsed > 0 else 0.0

    # ---- the run ------------------------------------------------------------

    def _commands(self):
        s, t = self.scene, f"{self.start_time:.3f}"
        out_w, out_h = s.output_size(self.params)
        tags =(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"] if s.matrix == "bt709"
                else ["-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m"])
        decode = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                  "-ss", t, "-i", s.url, "-map", "0:v:0", "-an", "-sn",
                  "-vf", f"scale={s.width}:{s.height},setsar=1", "-vsync", "cfr", "-r", s.fps,
                  "-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"]
        encode = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                  "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{out_w * self.params.frame_width_factor}x{out_h}",
                  "-framerate", s.fps, "-i", "pipe:0",
                  "-ss", t, "-i", s.url,
                  "-map", "0:v:0", "-map", "1:a:0?",
                  "-c:v", ENCODER, "-preset", "p5", "-tune", "hq", "-profile:v", "high",
                  "-rc", "vbr", "-cq", "21", "-b:v", "0", "-maxrate", "60M", "-bufsize", "120M",
                  "-forced-idr", "1", "-force_key_frames", f"expr:gte(t,n_forced*{SEGMENT_SECONDS})",
                  *tags,
                  "-c:a", "aac", "-b:a", "160k", "-ac", "2",
                  "-output_ts_offset", t, "-muxdelay", "0", "-muxpreload", "0",
                  "-f", "hls", "-hls_time", str(SEGMENT_SECONDS), "-hls_list_size", "0",
                  "-hls_flags", "split_by_time+temp_file", "-hls_segment_type", "mpegts",
                  "-start_number", str(self.start_seg),
                  "-hls_segment_filename", str(self.out_dir / "%d.ts"),
                  str(self.out_dir / f"run-{self.start_seg}.m3u8")]
        return decode, encode

    def _convert(self, conv, frame):
        try:
            return conv.process(frame)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if not free_comfyui(log):
                raise
            time.sleep(2)
            return conv.process(frame)

    def _run(self):
        s = self.scene
        in_size = s.width * s.height * 3 // 2
        try:
            ensure_headroom(log)
        except Exception as e:
            log(f"VRAM check failed: {e!r}")
        decode, encode = self._commands()
        dec_log = open(self.out_dir / "decode.log", "ab")
        enc_log = open(self.out_dir / "encode.log", "ab")
        dec = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=dec_log, bufsize=0)
        enc = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=enc_log, bufsize=0)
        self._procs = [dec, enc]
        inq, outq = queue.Queue(maxsize=4), queue.Queue(maxsize=4)

        def put(q, item):
            while not self._stop.is_set():
                try:
                    q.put(item, timeout=0.2)
                    return True
                except queue.Full:
                    pass
            return False

        def reader():
            while not self._stop.is_set():
                buf = _read_exact(dec.stdout, in_size)
                if not put(inq, buf) or buf is None:
                    return

        def writer():
            try:
                while True:
                    buf = outq.get()
                    if buf is None:
                        break
                    enc.stdin.write(buf)
            except (BrokenPipeError, OSError):
                pass
            finally:
                try:
                    enc.stdin.close()
                except OSError:
                    pass

        threads = [threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)]
        for th in threads:
            th.start()

        try:
            out_w, out_h = s.output_size(self.params)
            conv = StereoConverter(out_w, out_h, self.params, matrix=s.matrix, in_size=(s.width, s.height))
            upscaled = f" -> {out_w}x{out_h}" if (out_w, out_h) != (s.width, s.height) else ""
            log(f"run scene={s.id} from seg {self.start_seg} ({self.start_time:.0f}s) "
                f"{s.width}x{s.height}{upscaled}@{s.fps_float:.3f} {s.matrix} {self.params.key()}")
            while not self._stop.is_set():
                while self.position_seg() > self.want_seg + AHEAD_SEGMENTS and not self._stop.is_set():
                    time.sleep(0.05)
                try:
                    buf = inq.get(timeout=0.2)
                except queue.Empty:
                    continue
                if buf is None:
                    break
                t0 = time.perf_counter()
                frame = torch.frombuffer(buf, dtype=torch.uint8).to("cuda", non_blocking=True)
                out = self._convert(conv, frame).cpu().numpy().tobytes()
                self.gpu_ms += (time.perf_counter() - t0) * 1000
                if not put(outq, out):
                    break
                self.frames += 1
                if self.frames % 300 == 0:
                    log(f"  scene={s.id} seg {self.position_seg()} {self.fps():.1f} fps, "
                        f"gpu {self.gpu_ms / self.frames:.1f} ms/frame")
        except Exception as e:  # surfaced to the HTTP layer through self.error
            self.error = repr(e)
            log(f"run scene={s.id} failed: {self.error}")
        finally:
            if self._stop.is_set():
                self.stop()
                try:
                    outq.put_nowait(None)
                except queue.Full:
                    pass  # the writer exits on the broken pipe instead
            else:
                outq.put(None)
            threads[1].join(timeout=30)
            if not self._stop.is_set():
                try:
                    enc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    enc.kill()
            dec.kill()
            dec_log.close()
            enc_log.close()
            if enc.returncode not in (0, None, -9) and not self._stop.is_set() and not self.error:
                self.error = f"encoder exited {enc.returncode}, see {self.out_dir / 'encode.log'}"
            self.done = True
            log(f"run scene={s.id} from seg {self.start_seg} ended at seg {self.position_seg()} "
                f"({self.frames} frames, {self.fps():.1f} fps){' stopped' if self._stop.is_set() else ''}")
