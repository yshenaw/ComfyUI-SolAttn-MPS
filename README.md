# ComfyUI SolAttn MPS

[English](README.md) | [简体中文](README_zh-CN.md)

Apple Silicon Metal backend for [Sol-Attn](https://arxiv.org/abs/2607.24027), packaged as a ComfyUI model patch.

This MPS-only release adds tiled `simdgroup_matrix` kernels, fused Q/K/V block summaries, FP32 online softmax, and on-the-fly routing. It does not require CUDA or Triton.

## Status

Tested on:

- Apple M3 Ultra, 60 GPU cores
- macOS 26.5.1
- PyTorch 2.13.0
- ComfyUI 0.31.0
- MiniMax-H3 Turbo

The tiled Metal path supports float16 and bfloat16 attention with head dimensions 64 and 128. BQ64 is the default; BQ32 remains available through `SOL_ATTN_MPS_BQ=32` for comparison or compatibility testing.

## MiniMax-H3 launch requirements

Start ComfyUI with PyTorch SDPA:

```bash
python main.py --use-pytorch-cross-attention
```

Keep the checkpoint's default BF16/mixed precision. Do not add
`--force-fp16`, `--fp16-unet`, or `--fp16-text-enc`; `--bf16-vae` may remain
enabled. SolAttn uses dense attention during warm-up, outside its sigma window,
and after a kernel fallback, so the base attention path must also be stable.

In a matched 864x480 / 124-frame Turbo4 test, video and audio latents were 100%
non-finite without PyTorch SDPA. They were also 100% non-finite with SDPA when
the model/text encoder were forced to FP16. With SDPA and default precision,
both latents contained zero non-finite values and the complete 124-frame video
decoded normally.

An eventual `SaveVideo` error such as `avcodec_send_frame() returned 22` can be
a downstream symptom of those NaNs, not a video-node failure. Finite and
non-AAC-aligned audio saved successfully in a focused PyAV test, while a single
NaN sample reproduced that exact AAC error. The Patch Sol-Attn node rejects
these unsafe MiniMax-H3 MPS launch settings before sampling starts.

PyTorch 2.13 is recommended for the tiled Metal kernel. Some PyTorch 2.12 builds
do not ship the private `PrefillAttention.h` shader header; kernel compilation
then logs an error and falls back to the required PyTorch SDPA path. Output
remains valid, but that run does not receive SolAttn acceleration.

## Performance

Attention measurements on an M3 Ultra, using bfloat16 Q/K/V, 56 heads, head dimension 128, `tau=1.3`, and eight exact sink blocks:

| MiniMax-H3 workload | Packed tokens | Native MPS SDPA | SolAttn Metal | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 864x480, 124 frames, 5.17 seconds | 15,485 | 308.36 ms | 59.53 ms | 5.18x |
| 1280x720, 362 frames, 15.08 seconds | 99,869 | 14.898 s | 2.023 s | 7.36x |

MiniMax-H3 packs text, conditioning, reference, audio, and video rows into one
self-attention sequence, so the exact token count can vary with the prompt and
input media. The table uses the two validated workflows above as concrete
reference points rather than treating token count as an abstract model input.

### Current 480p end-to-end validation

The 864x480, 124-frame, 5.17-second workflow used four-step MiniMax-H3 Turbo.

| Backend | Complete generation |
| --- | ---: |
| Native PyTorch SDPA | 278.55 s (4m 39s) |
| Current SolAttn BQ64 | 194.18 s (3m 14s) |
| Speedup | **1.435x** |

The SolAttn sampler took 141.54 seconds. Its three sparse steps took 32.03,
32.02, and 32.76 seconds, averaging 32.27 seconds. Video VAE took 51.21 seconds.
The resulting H.264/AAC file decoded all 124 video frames and 161 audio frames.

### Current 480p, 15-second end-to-end comparison

Both backends used the same rewritten girl-group prompt, seed `20260821`,
864x480 resolution, 362 requested frames, 15.08 seconds, and four-step
MiniMax-H3 Turbo.

| Backend | Four-step sampler | Video VAE | Complete generation |
| --- | ---: | ---: | ---: |
| Native PyTorch SDPA | 864.24 s (14m 24s) | 152.31 s | 1,051.78 s (17m 32s) |
| Current SolAttn BQ64 | 560.53 s (9m 21s) | 152.35 s | 756.66 s (12m 37s) |
| Speedup | **1.542x** | - | **1.390x** |

SolAttn saved 303.71 seconds in the sampler and 295.12 seconds across the
complete generation. SDPA steps took 218.91, 217.63, 213.88, and 213.82
seconds. SolAttn kept the first step dense at 221.72 seconds; its sparse steps
took 113.11, 112.90, and 112.79 seconds, averaging 112.93 seconds. Both final
H.264/AAC files decoded 359 video frames over 15.075 seconds and 472 audio
frames. Beginning, middle, and end frames preserved the five-person stage
composition in both outputs.

### Current 720p, 5-second end-to-end comparison

Both backends used the same paper-airplane prompt, seed `20260812`, 1280x720
resolution, 124 frames, and four-step MiniMax-H3 Turbo.

| Backend | Four-step sampler | Video VAE | Complete generation |
| --- | ---: | ---: | ---: |
| Native PyTorch SDPA | 596.53 s (9m 57s) | 95.63 s | 731.27 s (12m 11s) |
| Current SolAttn BQ64 | 417.50 s (6m 58s) | 96.03 s | 560.45 s (9m 20s) |
| Speedup | **1.429x** | - | **1.305x** |

The SDPA steps took 156.96, 147.61, 146.20, and 145.76 seconds. SolAttn kept
the first step dense at 158.28 seconds; its sparse steps took 86.26, 86.14, and
86.82 seconds, averaging 86.40 seconds. Both H.264/AAC outputs decoded all 124
video frames and 161 audio frames. Beginning, middle, and end frames preserved
the paper airplane, alpine lake, and mountain composition in both outputs.

### Current 720p, 15-second end-to-end comparison

The current SolAttn BQ64 run used the same rewritten girl-group prompt and seed
`20260821` as the original native SDPA baseline: 1280x720, 362 requested frames,
15.08 seconds, and four-step MiniMax-H3 Turbo.

| Backend | Four-step sampler | Video VAE | Complete generation |
| --- | ---: | ---: | ---: |
| Native PyTorch SDPA | 3,504.37 s (58m 24s) | 284.34 s | 3,829.38 s (63m 49s) |
| Current SolAttn BQ64 | 1,933.02 s (32m 13s) | 284.66 s | 2,282.51 s (38m 03s) |
| Speedup | **1.813x** | - | **1.678x** |

SolAttn saved 1,571.35 seconds in the sampler and 1,546.87 seconds across the
complete generation. Its dense first step took 897.40 seconds; the three sparse
steps took 347.55, 342.30, and 345.76 seconds, averaging 345.20 seconds. The
final H.264/AAC file decoded 359 video frames over 15.075 seconds and 472 audio
frames. Beginning, middle, and end frames remained coherent, and the final
SolAttn frame retained the requested five-person composition.

Performance depends on sequence length, route density, model architecture, denoising schedule, and Apple GPU generation.

## Installation

Clone or place this directory under ComfyUI custom nodes:

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/yshenaw/ComfyUI-SolAttn-MPS.git
```

Restart ComfyUI. On macOS, no Triton installation is required.

## Usage

1. Load the diffusion model normally.
2. Insert **Patch Sol-Attn** after the model loader or model LoRA node.
3. Connect the patched model to the scheduler and guider.
4. Start with `tau=1.3`, `start_percent=0.2`, `end_percent=0.9`, and `min_tokens=4096`.

MiniMax-H3 defaults preserve packed conditioning rows through the exact sink. Sequences shorter than `min_tokens`, cross-attention, masked attention, and unsupported layouts fall back to ComfyUI's existing attention path.

## MPS Support

| Dtype | Head dimension | Path |
| --- | ---: | --- |
| float16 | 64, 128 | Tiled Metal |
| bfloat16 | 64, 128 | Tiled Metal |
| float16 | Other dimensions up to 128 | Scalar Metal fallback |
| Other floating-point inputs | Any | Portable PyTorch fallback |

The tiled path uses:

- 64-token SolAttn blocks
- BQ64 and BK64 tiles
- 8x8 `simdgroup_matrix` operations
- fused Q/K/V block summaries
- FP32 post-QK scaling and online softmax
- Triton-style V-sum weighting
- on-the-fly routing with no global route matrix

## Attribution

This project is derived from:

- [kijai/ComfyUI-SolAttn_triton](https://github.com/kijai/ComfyUI-SolAttn_triton)
- [Sol-Attn paper](https://arxiv.org/abs/2607.24027)
- [NVLabs Sana Sol-Attn implementation](https://github.com/NVlabs/Sana/tree/sol-engine/techniques/sparse_backends/sol_attn)

See [NOTICE](NOTICE) for attribution details.

## License

Released under the [MIT License](LICENSE).


