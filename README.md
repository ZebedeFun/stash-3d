# stash-3d

Watch your 2D [Stash](https://github.com/stashapp/stash) scenes in 3D on a VR headset.

stash-3d converts a 2D video to side-by-side 3D **while you watch it**: it estimates depth for
every frame on your GPU, builds a second eye from it, and streams the result to
[HereSphere](https://heresphere.com) through [Stash-VR](https://github.com/o-fl0w/stash-vr).
Nothing is converted ahead of time and nothing is written next to your files. Seeking works,
funscripts and heatmaps keep working, and VR scenes are left alone.

```
Quest / HereSphere ──► Stash-VR ──/3d/──► stash-3d (GPU) ──► Stash's video stream
```

- **Works on your library as it is:** every scene that isn't VR opens in 3D. VR is recognised by
  its tags, filename or frame shape. A tag opts a scene out, or you can switch to tag-only mode.
- **Starts in about 1.5 s, seeks in about 1.5 s** (RTX 4080 Super, 1080p).
- **No configuration of its own:** Stash-VR passes it everything it needs.
- **Gives the GPU back:** it holds no VRAM while idle, and asks an idle ComfyUI to make room if the card is full.

> **Status:** early, single-user, NVIDIA only. It needs a Stash-VR build with the 3D option
> (see [Install](#install)). That change has been offered to Stash-VR and isn't available yet.

---

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Watching in HereSphere](#watching-in-heresphere)
- [Settings](#settings)
- [Upscaling small sources](#upscaling-small-sources)
- [GPU memory and ComfyUI](#gpu-memory-and-comfyui)
- [Cache](#cache)
- [Troubleshooting](#troubleshooting)
- [How it works](#how-it-works)
- [Performance](#performance)
- [Limitations](#limitations)
- [Development](#development)
- [Credits and licences](#credits-and-licences)

---

## Requirements

- **An NVIDIA GPU** with NVENC and a current driver. It uses CUDA for depth and NVENC for
  encoding. Developed on an RTX 4080 Super; other recent GeForce/RTX cards should work but are
  untested. AMD and Intel GPUs are not supported.
- **Docker with GPU access**
  - Windows: Docker Desktop (WSL 2 backend). GPU support is built in.
  - Linux: Docker plus the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
  - Check it works: `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`
    should print your GPU.
- **Stash** with an API key (Settings → Security → API Key), if you use authentication.
- **Stash-VR with the 3D option** and **HereSphere** on the headset.
- About **7 GB of disk** for the image, plus the [cache](#cache) (20 GB by default).

## Install

You run two containers next to Stash: Stash-VR (which you may already have) and stash-3d. They
must share a Docker network so Stash-VR can reach stash-3d by name. stash-3d needs no port open
to your LAN.

### 1. Get the images

**stash-3d**: use the published image (about 7 GB, no login needed):

```bash
docker pull ghcr.io/zebedefun/stash-3d:latest
```

or build it yourself from this repo:

```bash
git clone https://github.com/ZebedeFun/stash-3d.git
cd stash-3d
docker build -t ghcr.io/zebedefun/stash-3d:latest .
```

**Stash-VR with the 3D option**: the change has been offered to Stash-VR's author. Stash-VR
has no licence yet, so the fork below is only published once they've agreed. Until then this
step isn't available; watch this repo for updates. Once it is, build it from the
`3d-converter` branch:

```bash
git clone -b 3d-converter https://github.com/ZebedeFun/stash-vr.git
cd stash-vr
docker build -t stash-vr-3d:latest .
```

### 2. Compose file

Copy [`docker-compose.example.yml`](docker-compose.example.yml) and
[`.env.example`](.env.example) into a folder, rename them to `docker-compose.yml` and `.env`,
and fill in `.env`:

```ini
STASH_GRAPHQL_URL=http://192.168.1.10:9999/graphql
STASH_API_KEY=your-stash-api-key
```

Everything else can stay at its default; see [Settings](#settings).

The relevant part of the compose file:

```yaml
services:
  stash-vr:
    image: stash-vr-3d:latest
    ports:
      - "9666:9666"
    environment:
      - STASH_GRAPHQL_URL=${STASH_GRAPHQL_URL}
      - STASH_API_KEY=${STASH_API_KEY}
      - CONVERTER_URL=http://stash-3d:9669
      - THREED_MODE=${THREED_MODE:-auto}

  stash-3d:
    image: ghcr.io/zebedefun/stash-3d:latest
    volumes:
      - ./stash-3d-cache:/cache
    extra_hosts:
      - "host.docker.internal:host-gateway"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

Then:

```bash
docker compose up -d
docker compose logs -f stash-3d
```

You should see `listening on :9669`. The GPU worker starts the first time a 3D scene is opened.

If you already run Stash-VR in another compose file, add `CONVERTER_URL` to it, switch its
image, and put both services on the same network.

### 3. Choose which scenes play in 3D

By default (`THREED_MODE=auto`) **every scene that isn't VR plays in 3D**, with no tagging
needed. A scene counts as VR, and is left exactly as Stash-VR serves it today, if any of these
is true:

1. It has one of Stash-VR's format tags: `DOME`, `SPHERE`, `FISHEYE`, `MKX200`, `RF52`, `SBS`,
   `TB`, `CUBEMAP`, `EAC`.
2. It has a VR tag: `Virtual Reality` or `VR` (change with `THREED_VR_TAGS`).
3. Its filename has a VR marker as used by HereSphere and VR studios: `_LR`, `_RL`, `_TB`,
   `_3DH`, `_3DV`, `_SBS`, `_180`, `_360`, `_VR180`, `_MKX200`, `_FISHEYE190`, `_RF52`, …
4. Its frame has a VR shape: 2:1 and at least 3000 px wide, square and at least 2000 px, or
   anything 5000 px wide or more.

Checks 2–4 exist for VR files that aren't tagged and rely on HereSphere recognising the
filename; without them those would be wrongly converted. When a check is wrong it errs safe: a
2D scene mistaken for VR just plays in 2D.

To adjust single scenes:

- **Keep a scene in 2D:** tag it `2D` (change with `THREED_SKIP_TAG`). This always wins.
- **Force a scene into 3D** that a filename or shape check mistook for VR: give it the tag in
  `THREED_TAG` (e.g. `FLAT`), or list its id in `THREED_SCENES`. A Stash-VR format tag still
  wins over both, because Stash-VR has already decided the scene is VR.

If you'd rather opt in scene by scene, set `THREED_MODE=tag` and `THREED_TAG=FLAT` (or any
tag): then only scenes with that tag, plus `THREED_SCENES`, play in 3D.

### 4. Let the headset in

The headset only talks to Stash-VR (port 9666 above). If HereSphere shows Stash-VR's
"Loading..." page and never gets past it, your firewall is blocking that port. On Windows, allow
inbound TCP on it in Windows Defender Firewall.

## Watching in HereSphere

1. In HereSphere's browser, open `http://<your-pc>:9666/heresphere` (as you would for Stash-VR).
2. Open a 2D scene. It plays on a flat virtual screen, in 3D.
3. Scrub and skip as normal. A jump to a part not yet converted takes about 1.5 s.

When you open a scene's page, Stash-VR tells stash-3d to warm up, so pressing play is quick.

The picture is sent as **half side-by-side** by default: each eye squeezed to half width in a
normal 16:9 frame. That is what HereSphere assumes for side-by-side video, so it un-squeezes it
to the right shape on its own, with Aspect Ratio left on Auto. If you prefer the sharper
**full side-by-side** (each eye at full width, `SBS_LAYOUT=full`), HereSphere stretches it
sideways unless you set **Aspect Ratio → Standard** for the scene.

If a scene shows **two pictures side by side** instead of 3D, HereSphere didn't apply the
side-by-side format, usually because it remembered settings from playing that scene in 2D
before. Set the format to side-by-side (SBS) in HereSphere's video settings for that scene.

To watch a scene in plain 2D instead, tag it `2D` (or use a Stash-VR without the converter).
HereSphere sets the format per video, so one entry can't offer both.

## Settings

### Stash-VR

| Variable | Default | |
|---|---|---|
| `CONVERTER_URL` | none | Enables 3D. Where Stash-VR reaches stash-3d, e.g. `http://stash-3d:9669`. |
| `THREED_MODE` | `auto` | `auto`: every scene that isn't VR plays in 3D. `tag`: only scenes with `THREED_TAG`. |
| `THREED_TAG` | none | Scenes with this tag always play in 3D (in `tag` mode: only these). |
| `THREED_SCENES` | none | Comma separated scene ids that always play in 3D. |
| `THREED_SKIP_TAG` | `2D` | Scenes with this tag never play in 3D. |
| `THREED_VR_TAGS` | `Virtual Reality,VR` | Tags that mark a scene as VR, so it is never converted. |

Tags match on name or alias, ignoring case. See [step 3](#3-choose-which-scenes-play-in-3d) for
the full order of rules.

Everything else is Stash-VR's usual configuration. With `CONVERTER_URL` unset, Stash-VR behaves
exactly as without this feature.

### stash-3d

All optional.

| Variable | Default | |
|---|---|---|
| `STRENGTH` | `0.8` | Depth strength: the largest left/right shift, in % of frame width. Higher = deeper, less comfortable. 0.4–1.2 is the useful range. |
| `CONVERGENCE` | `0.8` | Which depth sits at the screen surface (0–1). Higher puts most of the picture behind the screen; lower values bring more of it out towards you. |
| `SBS_LAYOUT` | `half` | `half`: each eye squeezed into a 16:9 frame; HereSphere shows it at the right shape automatically. `full`: each eye at full width (2× wide frame), sharper and twice the bitrate, but needs HereSphere's Aspect Ratio set to Standard. |
| `GPU_IDLE_RELEASE_SECONDS` | `60` | How long the GPU worker waits with nothing to do before exiting and freeing all VRAM. |
| `CACHE_MAX_GB` | `20` | Cache size cap. |
| `CACHE_MAX_AGE_HOURS` | `24` | Scenes not watched for this long are deleted from the cache. |
| `COMFYUI_URL` | `http://host.docker.internal:8188` | Your ComfyUI, asked to unload models when VRAM runs short. Empty = never. |
| `MIN_FREE_VRAM_GB` | `1` | Ask ComfyUI to unload if less than this is free when a conversion starts. |
| `MAX_SIDE` | `1920` | Largest width or height of each eye. 4K sources are scaled down to this. |
| `UPSCALE` | `off` | `off`, or an RTX Video Super Resolution model (e.g. `ULTRA`) that enlarges smaller sources up to `MAX_SIDE`. Needs an image built with `WITH_UPSCALE=1`. See [Upscaling small sources](#upscaling-small-sources). |
| `ENCODER` | `h264_nvenc` | Video encoder. |
| `PORT` | `9669` | Port stash-3d listens on inside its network. |

Changing `STRENGTH`, `CONVERGENCE`, `SBS_LAYOUT` or `UPSCALE` starts a fresh cache for each scene, since the picture differs.

## Upscaling small sources

Optional, off by default. With `UPSCALE` set, sources smaller than `MAX_SIDE` (720p, 480p, …) are
enlarged on the GPU with NVIDIA's RTX Video Super Resolution before depth, so a 720p scene plays
at 1080p per eye. It mostly cleans up compression blockiness and sharpens edges; it doesn't invent
much fine detail. Sources already at `MAX_SIDE`, or within 10% of it, are left alone.

It uses NVIDIA's `nvidia-vfx` package, which is proprietary and about 430 MB, so the published
image leaves it out. Build your own with it:

```
docker build --build-arg WITH_UPSCALE=1 -t stash-3d:upscale .
```

then use `image: stash-3d:upscale` and set `UPSCALE=ULTRA` in your compose file. Without the
package, or if the effect can't load, stash-3d logs `RTX upscaling unavailable` and enlarges
with plain bicubic instead.

| Model | Use |
|---|---|
| `LOW`, `MEDIUM`, `HIGH`, `ULTRA` | Typical compressed video, fastest to most detailed. |
| `HIGHBITRATE_LOW` … `HIGHBITRATE_ULTRA` | Clean, high-bitrate sources; less artifact smoothing. |
| `STREAMING_MEDIUM`, `STREAMING_ULTRA` | Heavily compressed, stream-quality video. RTX 30 series or newer. |
| `BICUBIC` | No AI; for comparison. |

On an RTX 4080 Super, `ULTRA` from 720p to 1080p adds about 1.6 ms of GPU time per frame (a
720p30 scene converts at about 2.4× real time instead of 2.9×). The stream is about twice the
bitrate of the unscaled one. Needs an RTX (Turing or newer) card, and on Linux a driver of 570.190
or newer.

Stash-VR still advertises an upscaled scene at its source resolution; only the label is wrong.

## GPU memory and ComfyUI

stash-3d does all its GPU work in a separate worker process:

- **Idle:** the worker isn't running, so it holds **no VRAM at all**.
- **Watching:** the worker holds about 1.2 GB.
- **Afterwards:** a conversion stops 2 minutes after the headset's last request, and the worker
  exits 60 s later (`GPU_IDLE_RELEASE_SECONDS`), handing back every byte.

To free it immediately, e.g. before a big ComfyUI job:

```bash
docker compose exec stash-3d python -c "import urllib.request as u; print(u.urlopen(u.Request('http://localhost:9669/free', method='POST')).read().decode())"
```

or, if you publish its port to localhost (`127.0.0.1:9669:9669`), `curl -X POST http://localhost:9669/free`.

In the other direction, if the card is nearly full when a conversion starts, or it runs out of
memory mid-way, stash-3d asks ComfyUI at `COMFYUI_URL` to unload its models and retries. It
only does so when **ComfyUI's queue is empty**, so a running ComfyUI job is never interrupted;
an idle ComfyUI just reloads its models next time. Set `COMFYUI_URL=` (empty) to turn this off.

## Cache

Converted chunks are kept in `/cache` (mount a folder there), so going back over something you
just watched is instant. Every minute stash-3d removes whole scenes from it: any not watched for
24 h, then the least recently watched while the total is over 20 GB. The scene playing is never
removed.

For scale, with the default half SBS: about 9 GB per hour of 60 fps video, 3–5 GB per hour at
24–30 fps (double that with `SBS_LAYOUT=full`).

Use a **bind-mounted folder**, not a named Docker volume. On Docker Desktop, volumes live in a
virtual disk that does not shrink when files are deleted.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| HereSphere stuck on "Loading..." | Firewall blocking Stash-VR's port from the headset. See [Install step 4](#4-let-the-headset-in). |
| A 2D scene plays in 2D | Something says it's VR: a format or VR tag, a filename marker (e.g. `_180`), or a VR-sized 2:1/1:1 frame, or it has the skip tag. Force it with `THREED_TAG` or `THREED_SCENES`. If it has a Stash-VR format tag (e.g. `SBS`) by mistake, remove that tag: Stash-VR is showing it as VR. |
| A VR scene gets converted | Nothing marks it as VR. Give it a format tag (best: HereSphere then also gets the right projection) or a VR tag. |
| Two pictures side by side | Set HereSphere's format to SBS for that scene. See [Watching](#watching-in-heresphere). |
| 3D but stretched sideways | You're on `SBS_LAYOUT=full`: set HereSphere's Aspect Ratio to Standard, or switch back to `half`. |
| Picture never starts | `docker compose logs stash-3d`. A GPU error usually means Docker can't see the GPU; run the `nvidia-smi` check from [Requirements](#requirements). |
| `400 ... must come through stash-vr` | Something called stash-3d directly. Only Stash-VR should. |
| Stutters on 60 fps scenes | 60 fps 1080p converts at about 1.3× real time on an RTX 4080 Super; slower cards may not keep up. |
| Starts slowly after a while idle | Expected: the GPU worker restarts (about 4.5 s). Opening the scene's page first hides most of it. |

`GET /health` on stash-3d shows the GPU state and the current conversion's speed.

## How it works

For each frame:

1. **Depth.** [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2)
   estimates relative depth on a 518-pixel-wide grid.
2. **Steadying.** The depth map is normalised, blended 50/50 with the previous frame's so it
   doesn't flicker, and reset on scene cuts.
3. **Shift.** Depth becomes a sideways shift per pixel: nearer things shift more. The depth at
   the 90th percentile sits at the screen surface.
4. **Second eye.** Each eye's view is built by moving pixels by half the shift in opposite
   directions, the nearer pixel winning where two land together. The gaps that open behind
   foreground edges are filled from the background side, then softened.
5. **Encode.** The two eyes go side by side, each squeezed to half width (1920×1080 for a
   1080p source; 3840×1080 with `SBS_LAYOUT=full`), and NVENC encodes them into 2-second HLS
   chunks, with the scene's audio. Sources larger than 1920 px are scaled down first, and
   Stash-VR advertises the stream as 1080p.

A conversion starts at whichever chunk the player asks for and runs up to 30 s ahead of it. A
request outside that range is a seek: it restarts there. Chunks follow the same timeline as
Stash's own HLS, so the player sees one continuous video.

## Performance

Measured on an RTX 4080 Super with an i9-14900KF, 1080p sources:

| | |
|---|---|
| First picture, warm | 1.4–1.5 s |
| First picture, GPU worker released | about 4.5 s |
| Seek to an unconverted point | 1.2–1.7 s |
| GPU time per frame | 11–13 ms |
| Speed, 24 fps source | about 2.8× real time |
| Speed, 60 fps source | about 1.3× real time |
| VRAM while running | about 1.2 GB |
| Stream bitrate, half SBS | about 10–20 Mbit/s (double with `SBS_LAYOUT=full`) |

## Limitations

- **One viewer at a time.** A second headset playing 3D interrupts the first.
- **NVIDIA only.**
- **60 fps on slower cards** may not keep up.
- **The depth is estimated**, so expect occasional errors: flat-looking scenes, or soft edges
  around hair and fingers.
- **Played only through HereSphere** via Stash-VR's HereSphere API; DeoVR is untested.

## Development

```
app/server.py    HTTP: playlist, chunks, /prepare, /free, /health; cache sweeper. No CUDA.
app/gpu.py       GPU worker process and the server's handle on it
app/pipeline.py  One conversion: ffmpeg decode -> GPU -> NVENC HLS
app/stereo.py    Depth, smoothing and the stereo warp (PyTorch)
app/scene.py     Scene probing and settings
app/upscale.py   Optional RTX Video Super Resolution of small sources
app/comfy.py     Asking an idle ComfyUI to free VRAM
```

To experiment with settings without restarting, add `?strength=1.0&convergence=0.8&layout=full`
(or `&upscale=ULTRA`) to the playlist URL; each combination gets its own cache.

## Credits and licences

stash-3d is released under the [MIT licence](LICENSE).

It builds on:

- **Depth Anything V2 Small**: Apache-2.0. Downloaded into the image at build time. (The Base
  and Large models are CC-BY-NC and are not used.)
- **PyTorch** (BSD-3-Clause), **Hugging Face Transformers** (Apache-2.0), and the NVIDIA CUDA
  runtime in the `pytorch/pytorch` base image.
- **FFmpeg** from Ubuntu's packages (GPL build). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **NVIDIA nvidia-vfx** (proprietary, NVIDIA licence terms), only in images you build with
  `WITH_UPSCALE=1`; never in the published image.
- **Stash-VR** by o-fl0w, which this plugs into.

Use it only with content you own or are entitled to watch.
