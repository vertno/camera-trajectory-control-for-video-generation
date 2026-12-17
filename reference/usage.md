# 早期航拍实验的运行指南

本文使用 `reference/experiment.toml` 和两份 240 步的 LoRA。要运行 360 段实验，请使用[步行与航拍实验指南](sekai360.md)。

数据准备、LoRA 训练、视频生成和轨迹评分各有独立入口。只复核已有的实验结果时，在仓库根目录运行 `python src/summarize.py` 即可。使用随仓库提供的适配器生成视频，需要另外准备 Wan 基座、VideoX-Fun 源码、首帧和轨迹。自行训练时还需要训练录像。以下示例使用 Linux shell，所有相对路径都从仓库根目录算起。

## 运行环境

| 操作 | 依赖 |
| --- | --- |
| 汇总仓库中的评分表 | Python 3.11 或更高版本的标准库 |
| 准备录像与相机轨迹 | NumPy、OpenCV，以及支持 libx264 的 FFmpeg |
| 训练 LoRA 或生成视频 | 支持 BF16 的 NVIDIA GPU、PyTorch 和指定版本的 VideoX-Fun。生成视频还需要 FFmpeg |
| 从视频估计相机位姿 | 支持 BF16 的 NVIDIA GPU、PyTorch、VGGT 源码与权重、Pillow、NumPy 和 FFmpeg |
| 用已估计的位姿重新算分 | Python 和 NumPy，使用 CPU 即可 |

参考 GPU 环境使用 PyTorch 2.9.1 的 CUDA 12.8 构建，配套的 torchvision 为 0.24.1。与模型加载及训练有关的主要库是 Diffusers 0.35.2、Transformers 4.57.6、PEFT 0.18.1 和 Accelerate 1.12.0。完整依赖以对应版本的上游项目为准。[VideoX-Fun 依赖清单](https://github.com/aigc-apps/VideoX-Fun/blob/7db4beaa19cd70ea4a5eca7d3740c711599bd10a/requirements.txt) · [VGGT 安装说明](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce#installation)

原实验在单张 RTX PRO 6000 Blackwell 96 GB 上训练。一次 16 步的试运行约用 7 分钟，两次 240 步的完整训练分别用了约 93 分钟和 94 分钟。PyTorch 记录的峰值预留显存约为 46 GiB。这些记录来自默认设置。显存紧张时，可以在训练中启用 VideoX-Fun 的 `--low-vram` 模式。生成时也可以通过 `--cpu-offload` 将部分模型暂时转移到主存。

## 获取本项目的 LoRA 权重

本轮使用的两份权重分别来自训练种子 13 和 42，都是各自第 240 步的最终结果。每个文件的大小为 137,676,560 字节（约 131.3 MiB）。若克隆时跳过了大文件下载，在仓库根目录运行下面的命令即可单独取回这两份文件。[种子 13 的适配器](../results/adapters/wan22-camera-s13-240.safetensors) · [种子 42 的适配器](../results/adapters/wan22-camera-s42-240.safetensors) · [SHA-256 校验清单](../results/adapters.csv) · [Git LFS](https://git-lfs.com/)

```bash
git lfs pull --include="results/adapters/wan22-camera-s*-240.safetensors"
```

## 外部资源

下表中的路径是命令示例采用的目录布局。资源也可以放在其他磁盘，只需将命令中的路径改成对应位置。资源清单另列出了各上游版本、数据包内的目录名以及 VGGT 权重的 SHA-256 校验值。[资源清单](sources.toml)

| 资源 | 示例中的本地路径 | 获取位置 |
| --- | --- | --- |
| Sekai 游戏航拍录像和相机文件 | `data/sekai-game-drone/` | [Sekai 固定版本中的航拍压缩包](https://huggingface.co/datasets/Lixsp11/Sekai/blob/3cf08273b01fa2f6c7019f523c9383caf0583ffc/sekai-game-drone.zip) |
| VideoX-Fun 训练和推理代码 | `external/VideoX-Fun/` | [VideoX-Fun 源码快照](https://github.com/aigc-apps/VideoX-Fun/tree/7db4beaa19cd70ea4a5eca7d3740c711599bd10a) |
| Wan2.2 相机控制版基座 | `models/Wan2.2-Fun-5B-Control-Camera/` | [完整模型目录](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control-Camera/tree/4dde4056e00166c04fe5bebe48ca04575c6c58ea) |
| VGGT 估姿代码 | `external/vggt/` | [VGGT 源码快照](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce) |
| VGGT 估姿权重 | `models/VGGT-1B/model.pt` | [VGGT-1B 权重目录](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) |

Sekai 的完整航拍压缩包约为 8.92 GB，其中本实验选用的 136 对原始文件合计约 1.31 GB。Wan 模型目录约为 24.69 GB，VGGT 权重约为 5.03 GB，这些大小均不包含软件环境、转码文件和训练输出。基座生成不需要 VGGT，只有从生成视频估计机位时才会用到它。

## 准备数据

`src/prepare.py` 按片段编号寻找同名的 MP4 和 NPZ。`--raw` 应指向直接存放这两种文件的目录，`--out` 指向尚未存在的新目录。单片示例使用测试集地点 002 的 `00200310001_0004050_0004350`，原模型、运动轨迹和固定机位条件下的评分都可按这个编号查到。[片段清单](splits.csv) · [逐视频评分](../results/per_video.csv)

```bash
python src/prepare.py --raw data/sekai-game-drone \
  --clip 00200310001_0004050_0004350 --out data/example
```

`data/example` 包含转码后的视频、从该视频提取的首帧 PNG，以及两份轨迹文件。`.txt` 记录原航线，`.static.txt` 在每一帧重复起始机位。运行单片生成只需要准备这一对原始文件。训练使用完整片单，省略 `--clip` 即可在另一个目录中生成全部素材与 `train.json`、`dev.json`、`test.json`。

```bash
python src/prepare.py --raw data/sekai-game-drone --out data/reference
```

自选片段时可以通过 `--splits` 指定另一份 CSV，沿用 `clip`、`split`、`site` 和 `prompt` 列。若给出原录像和位姿文件的 SHA-256，准备程序也会核对下载内容。要与报告中的结果直接比较，应保留原片单及其地点划分。[数据划分与预处理](method.md#数据与地点划分)

## 训练适配器

训练入口从 `--data` 下的 `train.json` 读取样本，加载 `--model` 指定的相机控制版基座，并在 `--out` 创建新的训练目录。以下命令训练种子 13 的参考配置。

```bash
VIDEOX=external/VideoX-Fun
WAN=models/Wan2.2-Fun-5B-Control-Camera

python src/train.py --videox "$VIDEOX" --model "$WAN" \
  --data data/reference --out runs/seed13 --seed 13
```

程序先核对上游训练器的版本。正式运行会将启动参数和清单校验值写入 `run.json`，随后每 30 步保存一次适配器。训练结束后，用于生成的是 `runs/seed13/checkpoint-240.safetensors`。第二份参考适配器从相同的原模型独立训练，将种子换为 `42`，输出目录换为 `runs/seed42` 即可。两次训练可以在同一张卡上先后运行。[实验配置](experiment.toml) · [参考适配器记录](../results/adapters.csv)

在命令末尾加 `--dry-run` 可以核对训练器并打印实际参数。这一步只需准备匹配版本的 VideoX-Fun 源码。若要测试完整尺寸下的耗时，可另选一个输出目录并加 `--steps 16`。使用其他训练参数时，复制一份实验配置，再通过 `--recipe` 指定新文件即可。

## 生成视频

生成入口只需要基座、首帧和轨迹即可运行。下面的例子沿用 `data/example` 中的测试片。若已按完整片单准备了全部素材，也可以把 `DATA` 设为 `data/reference`。

```bash
VIDEOX=external/VideoX-Fun
WAN=models/Wan2.2-Fun-5B-Control-Camera
DATA=data/example
CLIP=00200310001_0004050_0004350
FIRST="$DATA/$CLIP.png"
POSE="$DATA/$CLIP.txt"

python src/generate.py --videox "$VIDEOX" --model "$WAN" \
  --first "$FIRST" --pose "$POSE" --out runs/base.mp4
```

下面的命令通过 `--adapter` 加载仓库随附的种子 13 权重。两次生成使用同一张首帧，第二次将航线换成固定机位。要比较自己训练的 LoRA，也可以把 `LORA` 换为训练输出目录中的适配器，例如 `runs/seed13/checkpoint-240.safetensors`。其余参数从同一份配置读取，包括决定初始噪声的生成种子 101。每次生成需要指定新的输出文件名。

```bash
LORA=results/adapters/wan22-camera-s13-240.safetensors

python src/generate.py --videox "$VIDEOX" --model "$WAN" \
  --first "$FIRST" --pose "$POSE" --adapter "$LORA" --out runs/lora-moving.mp4

python src/generate.py --videox "$VIDEOX" --model "$WAN" \
  --first "$FIRST" --pose "$DATA/$CLIP.static.txt" --adapter "$LORA" \
  --out runs/lora-static.mp4
```

## 估计机位与计算误差

`src/evaluate.py` 可以直接从一段视频估计机位，也可以读取已有的估计矩阵重新算分。以下命令使用刚生成的运动轨迹视频，将估计路线与游戏原航线比较，并把 VGGT 的估计矩阵保存为 NPY 文件。

```bash
POSE="${DATA:-data/example}/00200310001_0004050_0004350.txt"
python src/evaluate.py --video runs/lora-moving.mp4 --target "$POSE" \
  --vggt external/vggt --weights models/VGGT-1B/model.pt \
  --save-w2c runs/lora-moving-w2c.npy
```

输出中的 `nrmse` 是归一化平移误差，`rotation_deg_mean` 是以度为单位的平均旋转误差。`--target` 始终使用原片的运动轨迹，包括给 `lora-static.mp4` 评分时也是如此。这样，两个分数衡量的都是生成视频对同一条原航线的偏离程度。保存矩阵后可以在 CPU 上重算分数，无需再次运行 VGGT。

```bash
python src/evaluate.py --w2c runs/lora-moving-w2c.npy --target "$POSE"
```

根据存档评分，基座沿这条航线生成视频的平移误差约为 0.234。加载训练种子 13 的适配器后，同一条航线的误差约为 0.092。完整测试集的汇总还包括种子 42 的独立训练结果。[指标定义与汇总方式](../results/README.md)
