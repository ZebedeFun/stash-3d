# Third-party notices

stash-3d's own code is MIT licensed (see `LICENSE`). The Docker image also contains the
following, each under its own licence.

| Component | Licence | Source |
|---|---|---|
| Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`) | Apache-2.0 | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf |
| PyTorch (via the `pytorch/pytorch` base image) | BSD-3-Clause | https://github.com/pytorch/pytorch |
| NVIDIA CUDA runtime and cuDNN (in the base image) | NVIDIA CUDA EULA / cuDNN licence | https://docs.nvidia.com/cuda/eula/ |
| Hugging Face Transformers | Apache-2.0 | https://github.com/huggingface/transformers |
| FFmpeg 4.4 (Ubuntu 22.04 `ffmpeg` package) | GPL-2.0-or-later (Ubuntu's build enables GPL components) | Ubuntu source package: `apt-get source ffmpeg`, or https://launchpad.net/ubuntu/+source/ffmpeg |
| Ubuntu 22.04 base system | Various free licences | https://ubuntu.com/legal |

FFmpeg is run as a separate program; it is not linked into stash-3d. Its corresponding source
is available from Ubuntu as above.

Only the Small Depth Anything V2 model is used. The Base, Large and Giant models are licensed
CC-BY-NC-4.0 and are not included.
