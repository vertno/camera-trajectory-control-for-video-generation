"""根据首帧、文字提示和逐帧相机轨迹生成视频。可单独或同时加载主干 LoRA 和相机模块。"""
import argparse
import csv
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from adapters import check_pair, install_camera
from camera import read_camera_rows
from settings import DEFAULT_RECIPE, ROOT, read_toml


def scene_prompt(args, video):
    if args.prompt is not None:
        return args.prompt
    if "splits" not in video:
        return video["prompt"]
    with (args.recipe.parent / video["splits"]).open(encoding="utf-8-sig", newline="") as handle:
        matches = [r["prompt"] for r in csv.DictReader(handle) if r["clip"] == args.first.stem]
    if len(matches) != 1 or not matches[0].strip():
        raise ValueError("无法按首帧文件名找到唯一的场景描述，请用 --prompt 指定。")
    return matches[0]


def build_pipeline(videox, model, adapter, device, offload, shift, camera=None):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from omegaconf import OmegaConf
    from safetensors import safe_open
    from videox_fun.models import AutoTokenizer, AutoencoderKLWan3_8, Wan2_2Transformer3DModel, WanT5EncoderModel
    from videox_fun.pipeline import Wan2_2FunControlPipeline
    from videox_fun.utils import apply_gpu_memory_mode, filter_kwargs, merge_lora

    check_pair(adapter, camera)
    config_path = read_toml(ROOT / "reference/sources.toml")["videox"]["config"]
    cfg = OmegaConf.to_container(OmegaConf.load(videox / config_path))
    t, v, c = (cfg[k] for k in ("transformer_additional_kwargs", "vae_kwargs", "text_encoder_kwargs"))
    dtype = torch.bfloat16
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        str(model / t["transformer_low_noise_model_subpath"]), transformer_additional_kwargs=t,
        low_cpu_mem_usage=True, torch_dtype=dtype).eval()
    vae = AutoencoderKLWan3_8.from_pretrained(str(model / v["vae_subpath"]), additional_kwargs=v).to(dtype).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model / c["tokenizer_subpath"]), local_files_only=True)
    encoder = WanT5EncoderModel.from_pretrained(str(model / c["text_encoder_subpath"]), additional_kwargs=c,
                                               low_cpu_mem_usage=True, torch_dtype=dtype).eval()
    scheduler_options = dict(cfg["scheduler_kwargs"], shift=shift)
    scheduler = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler, scheduler_options))
    pipe = Wan2_2FunControlPipeline(transformer=transformer, transformer_2=None, vae=vae, tokenizer=tokenizer,
                                    text_encoder=encoder, scheduler=scheduler)
    apply_gpu_memory_mode(pipe, "model_cpu_offload" if offload else "model_full_load", device, dtype)
    if adapter:
        modules = dict(transformer.named_modules())
        with safe_open(str(adapter), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            names = [k.removesuffix(".lora_A.weight") for k in keys if k.endswith(".lora_A.weight")]
            if not names or keys != {n + suffix for n in names for suffix in (".lora_A.weight", ".lora_B.weight")}:
                raise ValueError("请选择原生 PEFT 适配器文件；此入口读取成对的 LoRA A/B 权重。")
            for n in names:
                a, b = (f.get_slice(n + suffix).get_shape() for suffix in (".lora_A.weight", ".lora_B.weight"))
                if n not in modules or a[0] != b[1] or tuple(modules[n].weight.shape) != (b[0], a[1]):
                    raise ValueError(f"适配器与基座中的层不匹配：{n}")
        pipe = merge_lora(pipe, str(adapter), 1.0, device=device, dtype=dtype, transformer_only=True)
    if camera:
        install_camera(pipe.transformer, camera)
    return pipe


def render(args, recipe):
    import torch
    from videox_fun.data import process_pose_file
    from videox_fun.utils import get_image_to_video_latent

    v, settings = recipe["video"], recipe["inference"]
    width, height, count = v["width"], v["height"], v["frames"]
    steps = settings["steps"] if args.steps is None else args.steps
    if steps < 1:
        raise ValueError("去噪步数至少为 1。")
    with Image.open(args.first) as image:
        if image.size != (width, height):
            raise ValueError(f"首帧尺寸应为 {width}×{height}。")
    if len(read_camera_rows(args.pose)) != count:
        raise ValueError(f"轨迹长度应为 {count} 帧。")
    device = torch.device("cuda:0")
    prompt = scene_prompt(args, v)
    pipe = build_pipeline(args.videox, args.model, args.adapter, device, args.cpu_offload, settings["shift"],
                          camera=args.camera)
    seed = settings["seed"] if args.seed is None else args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rays = process_pose_file(str(args.pose), width, height)
    if tuple(rays.shape) != (count, height, width, 6):
        raise ValueError("轨迹编码和视频尺寸无法对齐。")
    control = rays.permute(3, 0, 1, 2)[None].to(device=device, dtype=torch.bfloat16)
    del rays
    initial, mask, _ = get_image_to_video_latent(str(args.first), None, video_length=count, sample_size=[height, width])
    if mask[:, :, :1].any() or not (mask[:, :, 1:] == 255).all():
        raise ValueError("当前上游的掩码没有只保留首帧，请检查版本。")
    with torch.no_grad():
        video = pipe(prompt, num_frames=count, height=height, width=width,
                     negative_prompt=settings["negative_prompt"], generator=torch.Generator(device=device).manual_seed(seed),
                     guidance_scale=settings["guidance"], num_inference_steps=steps, control_video=None,
                     control_camera_video=control, ref_image=None, video=initial, mask_video=mask, shift=settings["shift"]).videos
    if (tuple(video.shape) != (1, 3, count, height, width) or not torch.isfinite(video).all()
            or video.min() < 0 or video.max() > 1):
        raise ValueError("生成结果的形状或数值异常。")
    return video[0].permute(1, 2, 3, 0).mul(255).round().byte().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videox", type=Path, required=True,
                        help="指定 VideoX-Fun 的源码根目录，参考版本见 reference/sources.toml。")
    parser.add_argument("--model", type=Path, required=True,
                        help="从指定的本地权重目录加载相机控制版 Wan2.2。")
    parser.add_argument("--first", type=Path, required=True,
                        help="指定生成所用的首帧图像。准备程序将原片的第一帧保存为 PNG。")
    parser.add_argument("--pose", type=Path, required=True,
                        help="指定逐帧相机轨迹。准备程序还为开发片和测试片生成 .static.txt，可作为固定机位的输入。")
    parser.add_argument("--out", type=Path, required=True,
                        help="将生成的视频保存到指定的新 MP4 文件。")
    parser.add_argument("--adapter", type=Path,
                        help="以强度 1.0 合入主干 LoRA。分阶段训练的 LoRA 还需指定 --camera。")
    parser.add_argument("--camera", type=Path, help="用六个训练后的张量完整替换相机模块。可单独使用。")
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE,
                        help="从指定的 TOML 文件读取视频尺寸和去噪参数，默认使用 reference/experiment.toml。")
    parser.add_argument("--prompt",
                        help="用指定的场景描述覆盖配置中的默认提示词。")
    parser.add_argument("--seed", type=int,
                        help="指定初始噪声的随机种子。参考实验的所有生成条件均使用 101。")
    parser.add_argument("--steps", type=int,
                        help="指定生成视频的去噪步数。参考实验使用 30 步。")
    parser.add_argument("--cpu-offload", action="store_true",
                        help="推理时将部分模型暂时转移到主存，以降低显存占用。")
    parser.add_argument("--ffmpeg", default="ffmpeg",
                        help="指定编码输出视频所用的 FFmpeg 可执行文件，默认使用系统搜索路径中的 ffmpeg。")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("输出文件已经存在，请另取文件名。")
    args.videox = args.videox.resolve()
    sys.path.insert(0, str(args.videox))
    os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    recipe = read_toml(args.recipe)
    v = recipe["video"]
    frames = render(args, recipe)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        dest = Path(tmp) / "video.mp4"
        subprocess.run([args.ffmpeg, "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s:v", f'{v["width"]}x{v["height"]}', "-r", str(v["fps"]), "-i", "pipe:0", "-an",
                        "-c:v", "libx264", "-preset", "fast", "-threads", "3", "-crf", "16",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)],
                       input=frames.tobytes(), check=True)
        os.link(dest, args.out)
    print(f"已生成 {args.out}。")


if __name__ == "__main__":
    main()
