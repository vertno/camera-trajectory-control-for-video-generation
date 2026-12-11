"""用带有逐帧相机轨迹的录像微调相机控制版 Wan2.2，并将训练所得的 LoRA 适配器保存到输出目录。"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from settings import DEFAULT_RECIPE, ROOT, digest, read_toml


def camera_trainer(videox, source):
    path = videox / source["trainer"]
    normalized = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(normalized).hexdigest() != source["trainer_sha256"]:
        raise ValueError("训练器内容与 sources.toml 不同；换版本前请重新检查首帧和位姿处理。")
    code = normalized.decode("utf-8")
    # 这三处影响输入本身。原实验另有计时和显存记录，与前向计算无关。
    changes = [
        ("                    fix_sample_size = list(map(lambda x: int(x), fix_sample_size))",
         "                    fix_sample_size = list(map(lambda x: int(x), fix_sample_size))\n"
         "                    resize_size = tuple(fix_sample_size)"),
        ("                    if control_camera_values is None:",
         "                    if control_camera_values is None:\n"
         '                        raise ValueError("相机控制训练需要逐帧位姿。")'),
        ('mask = get_random_mask(new_examples["pixel_values"][-1].size())',
         'mask = get_random_mask(new_examples["pixel_values"][-1].size(), image_start_only=True)'),
    ]
    for before, after in changes:
        if code.count(before) != 1:
            raise ValueError("无法唯一定位相机训练改动，请核对上游版本。")
        code = code.replace(before, after)
    return path, compile(code, str(path), "exec")


def training_arguments(recipe, source, args):
    t, v = recipe["train"], recipe["video"]
    steps = args.steps if args.steps is not None else t["steps"]
    seed = args.seed if args.seed is not None else t["seeds"][0]
    rate = args.learning_rate if args.learning_rate is not None else t["learning_rate"]
    if steps < 1 or not math.isfinite(rate) or rate <= 0 or t["rank"] < 1 or t["checkpoint_every"] < 1:
        raise ValueError("训练步数、学习率、LoRA 秩和保存间隔都须为正数。")
    switches = [
        "--boundary_type", "full", "--add_inpaint_info", "--config_path", source["config"],
        "--pretrained_model_name_or_path", str(args.model), "--train_data_dir", str(args.data),
        "--train_data_meta", str(args.metadata), "--output_dir", str(args.out),
        "--image_sample_size", v["width"], "--video_sample_size", v["width"],
        "--token_sample_size", v["width"], "--fix_sample_size", v["height"], v["width"],
        "--enable_bucket", "--train_mode", "control_camera_ref", "--control_ref_image", "first_frame",
        "--video_sample_n_frames", v["frames"], "--video_sample_stride", 1, "--video_repeat", 1,
        "--train_batch_size", t["batch_size"], "--gradient_accumulation_steps", t["gradient_accumulation"],
        "--vae_mini_batch", 1, "--dataloader_num_workers", 0, "--mixed_precision", "bf16",
        "--max_train_steps", steps, "--gradient_checkpointing", "--uniform_sampling",
        "--learning_rate", rate, "--lr_scheduler", "constant_with_warmup", "--lr_warmup_steps", t["warmup_steps"],
        "--adam_weight_decay", t["weight_decay"], "--adam_epsilon", t["adam_epsilon"],
        "--max_grad_norm", t["max_grad_norm"], "--checkpointing_steps", min(t["checkpoint_every"], steps),
        "--seed", seed, "--use_peft_lora", "--rank", t["rank"], "--network_alpha", t["alpha"],
        "--target_name", ",".join(t["target_modules"]),
    ]
    if args.low_vram:
        switches.append("--low_vram")
    return list(map(str, switches)), steps


def check_training_inputs(args):
    if not (args.model / "config.json").is_file():
        raise FileNotFoundError(f"请指定相机版 5B 权重的本地目录：{args.model}")
    records = json.loads(args.metadata.read_text(encoding="utf-8"))
    if not records:
        raise ValueError("训练清单里没有视频。")
    for row in records:
        for key in ("file_path", "control_file_path"):
            path = args.data / row[key]
            if not path.is_file():
                raise FileNotFoundError(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videox", required=True, type=Path,
                        help="指定 VideoX-Fun 源码根目录。参考实验使用的提交版本见 reference/sources.toml。")
    parser.add_argument("--model", required=True, type=Path,
                        help="从指定的本地权重目录加载相机控制版 Wan2.2。")
    parser.add_argument("--data", required=True, type=Path,
                        help="指定准备程序生成的数据目录，其中包含训练录像和对应的相机轨迹。")
    parser.add_argument("--metadata", type=Path,
                        help="指定训练清单的路径。默认读取数据目录中的 train.json。")
    parser.add_argument("--out", required=True, type=Path,
                        help="指定新的输出目录，用于保存运行参数和适配器。")
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE,
                        help="从指定的 TOML 文件读取实验配置，默认使用 reference/experiment.toml。")
    parser.add_argument("--seed", type=int,
                        help="指定训练种子。参考实验分别用 13 和 42 从同一份基座权重独立训练。")
    parser.add_argument("--steps", type=int,
                        help="指定训练的参数更新次数。参考实验训练 240 步，测量耗时的短训练使用 16 步。")
    parser.add_argument("--learning-rate", type=float,
                        help="覆盖实验配置中的学习率。")
    parser.add_argument("--low-vram", action="store_true",
                        help="启用 VideoX-Fun 的低显存训练模式。")
    parser.add_argument("--dry-run", action="store_true",
                        help="核对上游训练器，输出本次训练将使用的参数后退出。")
    args = parser.parse_args()
    args.videox, args.model, args.data, args.out = (p.resolve() for p in (args.videox, args.model, args.data, args.out))
    args.metadata = args.metadata.resolve() if args.metadata else args.data / "train.json"
    recipe = read_toml(args.recipe)
    source = read_toml(ROOT / "reference/sources.toml")["videox"]
    trainer, program = camera_trainer(args.videox, source)
    argv, steps = training_arguments(recipe, source, args)
    run = {"upstream_revision": source["revision"], "upstream_sha256": source["trainer_sha256"],
           "recipe_sha256": digest(args.recipe), "argv": argv}
    if args.dry_run:
        print(json.dumps(run, ensure_ascii=False, indent=2))
        return
    check_training_inputs(args)
    args.out.mkdir(parents=True, exist_ok=False)
    run["manifest_sha256"] = digest(args.metadata)
    run["attention"] = os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    (args.out / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chdir(args.videox)
    sys.path[:0] = [str(args.videox), str(trainer.parent)]
    sys.argv = [str(trainer), *argv]
    exec(program, {"__name__": "__main__", "__file__": str(trainer)})
    weights = args.out / f"checkpoint-{steps}.safetensors"
    print(f"已保存适配器 {weights.name}，SHA-256 为 {digest(weights)}。")


if __name__ == "__main__":
    main()
