# 视频生成中的相机轨迹控制

*Camera Trajectory Control for Video Generation*

本项目研究游戏航拍视频中的相机控制。模型从一张航拍图像出发，根据场景描述和指定航线生成接下来五秒的画面。航线记录了每一帧中相机的位置和朝向。例如，一条航线可以要求相机先向前飞，再沿山脊向左转。即使生成画面里的山体纹理有所变化，仍然可以从连续画面中估计相机经过的位置，检查它是否按时转弯。

项目在已有相机控制能力的 `Wan2.2-Fun-5B-Control-Camera` 上做低秩适配（LoRA）微调。训练只更新一组附加权重，基座模型可以直接用作对照。仓库收录了 CIE6004 计算机视觉课程项目的训练、生成和评测代码，以及从 Sekai 原片准备数据的程序。两次独立训练所得的最终 LoRA 权重随仓库提供，可以直接加载到基座上生成视频。实验使用的片段清单、配置和 72 次生成的评分也可以分别查阅。[本项目的 LoRA 权重](reference/usage.md#获取本项目的-lora-权重) · [准备数据与训练](reference/usage.md#准备数据) · [实验设计](reference/method.md) · [完整评测](results/README.md)

## 实验结果

训练使用了五个地点的 120 段航拍录像。测试使用另外三个地点的 12 段录像，原模型和微调模型接收相同的首帧、航线、提示词和初始噪声。为了衡量相机实际走过的路线，实验用 VGGT 从生成画面估计相机位置，再与游戏记录比较。[Sekai 数据集](https://huggingface.co/datasets/Lixsp11/Sekai) · [VGGT](https://github.com/facebookresearch/vggt)

| 测试条件 | 平均平移轨迹误差 ↓ |
| --- | ---: |
| 原模型接收原航线 | 0.358 |
| 微调模型接收原航线 | **0.272** |
| 微调模型接收固定机位指令，仍按原航线评分 | 0.585 |

**微调后，平均平移轨迹误差相对下降了 24.1%，12 段中有 9 段改善。** 从视频估计出的路线可以整体缩放，评分比较的是各个时刻相机所处的相对位置。镜头朝向的平均角度误差从 5.67° 升至 6.10°。画面细节也会丢失，例如开发集的雪山镜头里，首帧可见的彩旗在随后生成的画面中消失了。[逐片结果](results/README.md#逐片结果) · [逐视频评分](results/per_video.csv)

<img src="results/translation-by-clip.png" width="500" alt="十二段测试录像各对应一个点。虚线下方的九个点表示微调后沿原航线移动的误差变小，虚线上方的三个点表示误差变大。">

## 复核结果

在仓库根目录运行以下命令，可以从随仓库提供的评分表重算上表。汇总程序只使用 Python 3.11 或更高版本的标准库，无需 GPU。

```bash
python src/summarize.py
```

<details>
<summary>查看这条命令的完整输出</summary>

```json
{
  "clips": 12,
  "seeds": [
    13,
    42
  ],
  "base": 0.3576881116869403,
  "moving": 0.2716078998365501,
  "static": 0.5845425104467151,
  "relative_reduction_pct": 24.06571788042267,
  "improved": 9
}
```

</details>

评分表中的 72 条记录覆盖开发集和测试集，同一段原片在不同条件下各有一条记录。程序默认汇总测试集，把同一原片的结果配成一组。因此 `clips` 统计的是 12 段测试原片，`improved` 表示其中有 9 段在微调后得到了更低的平移误差。[统计方法](results/README.md#比较条件与统计单位)

## 训练与生成

运行指南选用一段 Sekai 测试录像作为示例。从上游取得相机控制版 Wan 和 VideoX-Fun，再从这段录像提取首帧与航线，就可以先生成原模型的对照视频。把仓库中任意一份 LoRA 的路径传给 `--adapter`，同一个程序就会用微调后的模型生成同一段镜头。两份权重均来自第 240 步，每份约 131.3 MiB，通过 Git LFS 分发。[种子 13 的权重](results/adapters/wan22-camera-s13-240.safetensors) · [种子 42 的权重](results/adapters/wan22-camera-s42-240.safetensors) · [生成示例](reference/usage.md#生成视频) · [Wan 相机控制模型](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control-Camera)

参考训练在一张 RTX PRO 6000 Blackwell 96 GB 上完成。两个随机种子分别从相同基座开始，各更新 240 步，耗时约 93 分钟和 94 分钟。两次训练中，PyTorch 记录的峰值预留显存均约为 46 GiB。[训练设置](reference/method.md#训练设置) · [实验配置](reference/experiment.toml)
