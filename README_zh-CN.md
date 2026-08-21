# ComfyUI SolAttn MPS

[English](README.md) | [简体中文](README_zh-CN.md)

面向 Apple Silicon 的 [Sol-Attn](https://arxiv.org/abs/2607.24027) Metal 后端，以 ComfyUI 模型补丁节点的形式提供。

本项目是纯MPS发布包，在macOS上使用`simdgroup_matrix`分块计算、融合Q/K/V block summary、FP32 online softmax和on-the-fly routing，不需要安装CUDA或Triton。

## 测试环境

- Apple M3 Ultra，60 核 GPU
- macOS 26.5.1
- PyTorch 2.13.0
- ComfyUI 0.31.0
- MiniMax-H3 Turbo

Metal tiled路径支持 float16/bfloat16、head dimension 64/128。默认使用 BQ64；可在启动ComfyUI前设置 `SOL_ATTN_MPS_BQ=32`，切回BQ32进行兼容性或对照测试。

## MiniMax-H3启动要求

使用PyTorch SDPA启动ComfyUI：

```bash
python main.py --use-pytorch-cross-attention
```

保持checkpoint默认的BF16/混合精度。不要添加`--force-fp16`、
`--fp16-unet`或`--fp16-text-enc`；`--bf16-vae`可以保留。SolAttn在dense
warm-up、sigma窗口之外和kernel回退时都会使用基础attention，因此基础路径也必须稳定。

在相同的864x480 / 124帧Turbo4测试中，未启用PyTorch SDPA时，video/audio
latent均为100%非有限值；启用SDPA但强制模型/文本编码器使用FP16时也同样如此。
启用SDPA并保持默认精度后，两种latent均为0个非有限值，完整124帧视频正常解码。

最终出现的`SaveVideo: avcodec_send_frame() returned 22`可能只是NaN的下游
症状，而不是保存节点故障。隔离测试中，有限音频和非AAC整数长度音频均可正常
保存；只加入一个NaN样本就会复现同一AAC错误。Patch Sol-Attn节点现在会在采样
开始前拒绝这些不安全的MiniMax-H3 MPS启动参数。

建议使用PyTorch 2.13运行tiled Metal kernel。部分PyTorch 2.12构建不包含私有
`PrefillAttention.h` shader header；此时kernel编译会记录错误并回退到必需的
PyTorch SDPA路径。输出仍然有效，但该次运行不会获得SolAttn加速。

## 性能

以下attention测试运行于M3 Ultra，配置为bfloat16 Q/K/V、56 heads、head dimension 128、`tau=1.3`，并保留8个conditioning sink blocks：

| MiniMax-H3工作负载 | Packed tokens | 原生MPS SDPA | SolAttn Metal | 加速 |
| --- | ---: | ---: | ---: | ---: |
| 864x480，124帧，5.17秒 | 15,485 | 308.36 ms | 59.53 ms | 5.18x |
| 1280x720，362帧，15.08秒 | 99,869 | 14.898 s | 2.023 s | 7.36x |

MiniMax-H3会把文本、conditioning、参考素材、音频和视频token打包到同一条self-attention序列，因此实际token数会随prompt和输入素材变化。表格中的视频规格用于说明这两个token规模对应的真实工作负载。

### 480p，5.17秒

864x480、124帧、4-step MiniMax-H3 Turbo：

| 后端 | 完整生成 |
| --- | ---: |
| 原生PyTorch SDPA | 278.55 s（4分39秒） |
| 当前SolAttn BQ64 | 194.18 s（3分14秒） |
| 加速 | **1.435x** |

SolAttn sampler为141.54秒。三个sparse steps分别为32.03、32.02、32.76秒，平均32.27秒。Video VAE为51.21秒。最终H.264/AAC文件完整解码124个视频帧和161个音频帧。

### 480p，15.08秒

两种后端使用相同的女团改写prompt、seed `20260821`、864x480、362个请求帧和4-step MiniMax-H3 Turbo：

| 后端 | 四步Sampler | Video VAE | 完整生成 |
| --- | ---: | ---: | ---: |
| 原生PyTorch SDPA | 864.24 s（14分24秒） | 152.31 s | 1,051.78 s（17分32秒） |
| 当前SolAttn BQ64 | 560.53 s（9分21秒） | 152.35 s | 756.66 s（12分37秒） |
| 加速 | **1.542x** | - | **1.390x** |

SolAttn在sampler阶段节省303.71秒，完整生成节省295.12秒。SDPA四步为218.91、217.63、213.88、213.82秒。SolAttn第一步保持dense，耗时221.72秒；三个sparse steps为113.11、112.90、112.79秒，平均112.93秒。两份视频均完整解码359个视频帧和472个音频帧，首中尾均保持五人舞台构图。

### 720p，5.17秒

两种后端使用相同的纸飞机prompt、seed `20260812`、1280x720、124帧和4-step MiniMax-H3 Turbo：

| 后端 | 四步Sampler | Video VAE | 完整生成 |
| --- | ---: | ---: | ---: |
| 原生PyTorch SDPA | 596.53 s（9分57秒） | 95.63 s | 731.27 s（12分11秒） |
| 当前SolAttn BQ64 | 417.50 s（6分58秒） | 96.03 s | 560.45 s（9分20秒） |
| 加速 | **1.429x** | - | **1.305x** |

SDPA四步为156.96、147.61、146.20、145.76秒。SolAttn第一步保持dense，耗时158.28秒；三个sparse steps为86.26、86.14、86.82秒，平均86.40秒。两份视频均完整解码124个视频帧和161个音频帧，首中尾均保持纸飞机、湖泊和雪山构图。

### 720p，15.08秒

当前SolAttn BQ64使用与原SDPA基线相同的女团改写prompt和seed `20260821`：1280x720、362个请求帧、15.08秒、4-step MiniMax-H3 Turbo。

| 后端 | 四步Sampler | Video VAE | 完整生成 |
| --- | ---: | ---: | ---: |
| 原生PyTorch SDPA | 3,504.37 s（58分24秒） | 284.34 s | 3,829.38 s（63分49秒） |
| 当前SolAttn BQ64 | 1,933.02 s（32分13秒） | 284.66 s | 2,282.51 s（38分03秒） |
| 加速 | **1.813x** | - | **1.678x** |

SolAttn在sampler阶段节省1,571.35秒，完整生成节省1,546.87秒。第一步dense为897.40秒，三个sparse steps为347.55、342.30、345.76秒，平均345.20秒。最终H.264/AAC文件完整解码359个视频帧和472个音频帧；首中尾画面连贯，SolAttn最终帧保持五人构图。

实际性能取决于序列长度、route density、模型架构、采样调度和Apple GPU代际。

## 安装

将仓库克隆到ComfyUI的`custom_nodes`目录：

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/yshenaw/ComfyUI-SolAttn-MPS.git
```

重启ComfyUI。macOS不需要安装Triton。

## 使用方法

1. 正常加载diffusion model。
2. 在model loader或LoRA节点后插入 **Patch Sol-Attn**。
3. 将补丁后的model连接到scheduler和guider。
4. 推荐从`tau=1.3`、`start_percent=0.2`、`end_percent=0.9`、`min_tokens=4096`开始。

MiniMax-H3默认通过exact sink保留packed conditioning rows。短于`min_tokens`的序列、cross-attention、masked attention和不支持的layout会回退到ComfyUI原有attention路径。

## MPS支持范围

| Dtype | Head dimension | 路径 |
| --- | ---: | --- |
| float16 | 64、128 | Tiled Metal |
| bfloat16 | 64、128 | Tiled Metal |
| float16 | 其他不超过128的维度 | Scalar Metal fallback |
| 其他浮点输入 | 任意 | Portable PyTorch fallback |

Tiled路径使用：

- 64-token SolAttn blocks
- BQ64和BK64 tiles
- 8x8 `simdgroup_matrix`
- 融合Q/K/V block summaries
- FP32 post-QK scaling与online softmax
- Triton风格V-sum weighting
- 不生成全局route matrix的on-the-fly routing

## 来源与致谢

本项目基于：

- [kijai/ComfyUI-SolAttn_triton](https://github.com/kijai/ComfyUI-SolAttn_triton)
- [Sol-Attn论文](https://arxiv.org/abs/2607.24027)
- [NVLabs Sana Sol-Attn参考实现](https://github.com/NVlabs/Sana/tree/sol-engine/techniques/sparse_backends/sol_attn)

详细来源信息见[NOTICE](NOTICE)。

## 许可证

本项目使用[MIT许可证](LICENSE)。
