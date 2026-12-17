# 在步行和航拍录像上训练相机控制模型

[项目首页](../README.md) · [五组评测](../results/sekai360/README.md) · [实验配置](sekai360.toml) · [片单与首帧描述](sekai360.csv) · [外部资源](sources.toml)

生成一段视频只需要相机控制版 Wan、VideoX-Fun、一张首帧和对应的相机轨迹。仓库已经保存了每段录像使用的文字描述。下面以 30 号雾中山路为例，先生成原模型和主干 LoRA 的结果，再介绍另外三种条件。所有命令使用 Bash，从仓库根目录运行。

## 权重与组合方式

本轮训练得到三份文件。主干 LoRA 在每个目标层上增加一个低秩更新，原来的参数仍由 Wan 提供。相机权重保存了整个 `control_adapter` 的六个张量，加载后会替换基座里的对应参数。

| 文件 | 训练任务 | 文件大小 | 使用方式 |
| --- | --- | ---: | --- |
| [wan22-s360-backbone-1080.safetensors](../results/adapters/wan22-s360-backbone-1080.safetensors) | 独立训练主干 LoRA | 131.3 MiB | 可以单用，也可以与相机模块直接组合 |
| [wan22-s360-camera-1080.safetensors](../results/adapters/wan22-s360-camera-1080.safetensors) | 全量训练相机模块 | 936.0 MiB | 可以单用，也可以搭配其中一份 LoRA |
| [wan22-s360-staged-540.safetensors](../results/adapters/wan22-s360-staged-540.safetensors) | 固定新相机模块后训练主干 LoRA | 131.3 MiB | 与上一行的相机模块配套使用 |

[权重清单](../results/sekai360/weights.csv)记录了文件大小、训练参数量和 SHA-256。分阶段 LoRA 的文件头还记录了它依赖的相机权重摘要。生成程序会在加载基座前核对这两份文件是否匹配。两份 LoRA 都按强度 1.0 合入。

仓库通过 [Git LFS](https://git-lfs.com/) 分发权重。只需要代码和测量结果时，可以先从仓库首页的 **Code** 菜单复制克隆地址，替换下方的 `<仓库地址>`，跳过大文件下载。已有本地仓库时，可以直接在根目录按需取回权重。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone "<仓库地址>"
cd camera-trajectory-control-for-video-generation
```

```bash
# 只试主干 LoRA
git lfs pull --include="results/adapters/wan22-s360-backbone-1080.safetensors"

# 需要本轮全部三份权重时再运行
git lfs pull --include="results/adapters/wan22-s360-*.safetensors"
```

## 准备一段录像

训练和生成需要支持 BF16 的 NVIDIA GPU。数据准备使用 NumPy、OpenCV 和支持 libx264 的 FFmpeg。Python 版本至少为 3.11。上游软件与基座的固定版本见[资源清单](sources.toml)，主要依赖及各程序需要的库见[运行环境](usage.md#运行环境)。

| 资源 | 示例目录 | 用途 |
| --- | --- | --- |
| [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun/tree/7db4beaa19cd70ea4a5eca7d3740c711599bd10a) | `external/VideoX-Fun` | 训练器与生成管线 |
| [Wan2.2-Fun-5B-Control-Camera](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control-Camera/tree/4dde4056e00166c04fe5bebe48ca04575c6c58ea) | `models/Wan2.2-Fun-5B-Control-Camera` | 五组公用的预训练模型 |
| [Sekai-Game](https://huggingface.co/datasets/Lixsp11/Sekai/tree/3cf08273b01fa2f6c7019f523c9383caf0583ffc) | `data/sekai-game-walking` 和 `data/sekai-game-drone` | 录像与逐帧相机参数 |
| [VGGT](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce) 和 [VGGT-1B](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) | `external/vggt` 和 `models/VGGT-1B/model.pt` | 从视频估计位姿，生成时可以省略 |

Sekai 的步行压缩包分成 `sekai-game-walking.zip.part_aa` 和 `sekai-game-walking.zip.part_ab`，按顺序合并后解压。航拍数据在 `sekai-game-drone.zip` 中。三个下载文件合计约 99.15 GB，片单实际使用的 390 对 MP4 和 NPZ 解压后合计约 15.25 GB，转码后的训练与测试素材约 1.32 GB。只运行下面的例子时，准备好与 `CLIP` 同名的一对文件即可。程序也接受把两种视角的所有文件放在同一个 `--raw` 目录下。

```bash
VIDEOX=external/VideoX-Fun
WAN=models/Wan2.2-Fun-5B-Control-Camera
RECIPE=reference/sekai360.toml
CLIP=00200100003_0009372_0011172
DATA=data/mountain-path
BACKBONE=results/adapters/wan22-s360-backbone-1080.safetensors
CAMERA=results/adapters/wan22-s360-camera-1080.safetensors
STAGED=results/adapters/wan22-s360-staged-540.safetensors

python src/prepare.py --raw data --recipe "$RECIPE" --clip "$CLIP" \
  --out "$DATA" --half-distance
```

程序在 30 fps 的原录像中取前五秒，按 24 fps 同步采集画面和位姿，包括两个端点，共 121 帧。输出目录中的 PNG 是转码视频的第一帧，TXT 为世界到相机的逐帧位姿和内参。`.half.txt` 保留了相机朝向，把每一帧相机中心相对起点的位移缩短到一半。准备数据和生成视频时均需指定新的输出路径。

## 用相同条件生成五种结果

`--recipe` 让生成程序按首帧文件名在片单中查找英文描述。换用自选图片时，通过 `--prompt` 传入相应描述即可。五组都使用种子 101，Flow Euler 采样 30 步，文字引导强度为 6，时间步偏移为 5，负面提示词为空。

```bash
INPUT=(--videox "$VIDEOX" --model "$WAN" --recipe "$RECIPE" --first "$DATA/$CLIP.png")
POSE="$DATA/$CLIP.txt"

python src/generate.py "${INPUT[@]}" --pose "$POSE" --out runs/base.mp4
python src/generate.py "${INPUT[@]}" --pose "$POSE" --adapter "$BACKBONE" --out runs/backbone.mp4
python src/generate.py "${INPUT[@]}" --pose "$POSE" --camera "$CAMERA" --out runs/camera.mp4
python src/generate.py "${INPUT[@]}" --pose "$POSE" --camera "$CAMERA" --adapter "$BACKBONE" --out runs/combined.mp4
python src/generate.py "${INPUT[@]}" --pose "$POSE" --camera "$CAMERA" --adapter "$STAGED" --out runs/staged.mp4
```

前两条命令都保留基座里的相机模块。第四条和第五条使用同一份相机权重，两者的区别在于主干 LoRA 训练时接收的相机信号。复核位移减半试验时，将第五条的 `--pose` 换成 `"$DATA/$CLIP.half.txt"`，同时指定新的输出文件。正式试验只对 17 号和 30 号做了这项检查。

## 数据划分和训练设置

Sekai-Game 的两类压缩包里有 1,618 段步行和 932 段航拍录像。按这个比例，360 段训练录像中有 228 段步行和 132 段航拍。训练地点为 001、003、004、005、007。002、008、009 留给测试，测试使用 19 段步行和 11 段航拍。训练清单有 86 段与早期航拍训练集重合。新测试集避开了早期实验已经用过的全部片段。

每段录像只取首帧交给 [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)，让它描述地形、物体和光照，尽量避免提及镜头运动。生成描述时使用的英文指令见 [sources.toml](sources.toml)。模型有时会误认物体，片单保留了实验实际使用的文字。训练期间关闭随机丢弃提示词的功能。复用片单时无需部署描述模型。

三次训练均从相机控制版 Wan 的原始视频主干开始，种子为 42，每段视频使用三次。独立训练的两组分别占用一张 A800 80 GB，可以同时运行。分阶段训练需要先取得相机模块的权重，两张卡各自处理一段录像，同步梯度后共同更新一次参数。

| 配置 | 主干 LoRA | 相机模块 | 分阶段的主干 LoRA |
| --- | ---: | ---: | ---: |
| 可训练参数 | 34,406,400 | 245,376,000 | 34,406,400 |
| 预热后的学习率 | 0.00005 | 0.000005 | 0.00005 |
| 预热步数 | 5 | 12 | 5 |
| 单次更新使用的录像 | 1 | 1 | 2 |
| 更新次数 | 1,080 | 1,080 | 540 |
| 每卡峰值预留显存 | 45.97 GiB | 45.76 GiB | 46.11 GiB |
| 训练步骤累计耗时 | 9 时 46 分 | 9 时 24 分 | 2 时 59 分 |

主干 LoRA 在 240 个线性层上训练，秩和缩放参数均为 16。相机模块使用全参数更新，视频主干冻结。两种训练都让模型预测去噪速度场，相机模块还额外比较相邻时刻潜变量的变化。具体地说，先从带噪潜变量中减去预测速度乘以噪声尺度，得到对干净视频的估计。已知的首帧位置保留真实值，然后分别计算估计视频和真实视频的时间差分。差分之间的平均绝对误差乘以 0.3 后加入原损失。实现见 [temporal_loss](../src/adapters.py)。

相机模块和主干 LoRA 的训练范围、学习率和损失都不同。分阶段训练还改变了批量大小和数据加载方式。上表比较的是三种完整配置的资源消耗，最后一列只计算第二阶段的时间。两次主干训练都把 360 段录像看了三遍。将双卡每一步收到的两段录像按卡号排开，三轮的样本顺序与单卡训练完全一致。[各轮训练统计](../results/sekai360/training.csv)列出了平均损失、每步耗时和显存记录。

## 从原始权重训练

```bash
python src/prepare.py --raw data --recipe "$RECIPE" --split train --out data/train360
TRAIN=(--videox "$VIDEOX" --model "$WAN" --recipe "$RECIPE" --data data/train360)

# 两项独立训练，可分别在不同 GPU 上启动
CUDA_VISIBLE_DEVICES=0 python src/train.py "${TRAIN[@]}" --arm backbone_lora --out runs/backbone
CUDA_VISIBLE_DEVICES=1 python src/train.py "${TRAIN[@]}" --arm control_adapter --out runs/camera

# 使用刚训练出的相机模块，在两张卡上训练一份新的主干 LoRA
torchrun --standalone --nproc-per-node=2 src/train.py "${TRAIN[@]}" --arm staged \
  --camera runs/camera/checkpoint-1080.safetensors --out runs/staged
```

只有一张可见卡时，前两项都指定设备 0，依次运行即可。若直接使用仓库提供的相机模块训练第二阶段，可以把最后一条命令的相机路径替换为 `"$CAMERA"`。使用自己训练的权重做分阶段推理时，同样需要把实际配套的两个文件传给生成程序。

训练入口会先检查上游脚本的 SHA-256，再在内存中应用首帧、相机输入、训练范围和保存逻辑的改动。给训练命令加上 `--dry-run` 可以在没有 GPU 时核对脚本及启动参数。正式运行会检查优化器实际更新的参数，每一轮保存一次训练出的权重。输出文件可用于推理，未包含用于中断续训的优化器状态。

## 从视频重新评分

```bash
python src/evaluate.py --target "$POSE" --video runs/backbone.mp4 \
  --vggt external/vggt --weights models/VGGT-1B/model.pt \
  --save-w2c runs/backbone-w2c.npy --save-intrinsics runs/backbone-K.npy

python src/motion.py --video runs/backbone.mp4 \
  --w2c runs/backbone-w2c.npy --intrinsics runs/backbone-K.npy
```

只测画面速度时，第二条命令只需传入 `--video`。同时传入位姿和内参后，程序还会计算抵消转向后的向外扩张速度。给减半试验评分时，目标文件也要换成对应的 `.half.txt`。

重投影和深度一致性另用 [VideoGPA 的 replicate_scorer.py](https://github.com/Hongyang-Du/VideoGPA/blob/91356baa923e2f6f6991e3f3377fa1b60cc441da/replicate_scorer.py) 计算。正式评测把同一机位的五种生成结果放在同一个以片段编号命名的目录下，使用 DA3-LARGE 和 LightGlue，每段取 10 帧，置信度阈值为 0。该评测器和模型由上游提供。[结果页](../results/sekai360/README.md)解释了每一列如何汇总。
