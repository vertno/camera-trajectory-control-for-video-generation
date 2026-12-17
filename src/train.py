"""用带有逐帧相机轨迹的录像训练 Wan2.2 的主干 LoRA 或相机模块。"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import adapters
from settings import DEFAULT_RECIPE, ROOT, digest, read_toml


def branch_trainer(code, arm, config):
    """在固定版本的训练器中接入实验改动，不改写上游文件。"""
    def replace(before, after, count=1):
        nonlocal code
        if code.count(before) != count:
            raise ValueError(f"无法定位训练器中的 {before[:60]}。")
        code = code.replace(before, after)

    def replace_block(begin, end, new):
        i = code.index(begin)
        replace(code[i:code.index(end, i)], new)

    data = '        enable_camera_info=args.train_mode == "control_camera_ref"'
    replace(data, f'        text_drop_ratio={config["text_drop_ratio"]},\n' + data)
    if arm == "control_adapter":
        place = "    # Create EMA for the transformer3d."
        replace(place, "    transformer3d.control_adapter.float()\n" + place)
        replace_block("                if args.motion_sub_loss and noise_pred.size()[2] > 2:",
                      "                # Gather the losses",
                      """                delta = adapters.temporal_loss(noisy_latents, noise_pred, sigmas, latents, mask_conditions)
                loss = loss + temporal_weight * delta

""")
    elif arm == "staged":
        freeze = "    transformer3d.requires_grad_(False)"
        replace(freeze, "    adapters.install_camera(transformer3d, frozen_camera)\n" + freeze)
        if config["workers"] > 0:
            workers = "num_workers=args.dataloader_num_workers,"
            replace(workers, workers + " prefetch_factor=1,", 2)
        replace("if epoch == first_epoch and step == 0:",
                "if epoch == first_epoch and step == 0 and accelerator.is_main_process:")

    loop = "    for epoch in range(first_epoch, args.num_train_epochs):"
    replace(loop, """    adapters.check_training(arm, accelerator.unwrap_model(transformer3d), optimizer)
    if accelerator.num_processes != world_size:
        raise ValueError("训练进程数和实验配置不符。")
""" + loop)
    checkpoint = "                if global_step % args.checkpointing_steps == 0:"
    replace_block(checkpoint, "                if args.validation_prompts is not None and global_step",
                  """                if global_step % args.checkpointing_steps == 0 or global_step == args.max_train_steps:
                    adapters.save_branch(arm, accelerator, transformer3d, optimizer, args.output_dir,
                                         global_step, frozen_sha)

""")
    replace_block("    # Create the pipeline using the trained modules and save it.",
                  "    accelerator.end_training()", "    accelerator.wait_for_everyone()\n")
    return code


def camera_trainer(videox, source, arm=None, config=None):
    trainer = "camera_trainer" if arm == "control_adapter" else "trainer"
    path = videox / source[trainer]
    normalized = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(normalized).hexdigest() != source[trainer + "_sha256"]:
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
    if arm:
        code = branch_trainer(code, arm, config)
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
        "--vae_mini_batch", 1, "--dataloader_num_workers", t.get("workers", 0), "--mixed_precision", "bf16",
        "--max_train_steps", steps, "--gradient_checkpointing", "--uniform_sampling",
        "--learning_rate", rate, "--lr_scheduler", "constant_with_warmup", "--lr_warmup_steps", t["warmup_steps"],
        "--adam_weight_decay", t["weight_decay"], "--adam_epsilon", t["adam_epsilon"],
        "--max_grad_norm", t["max_grad_norm"], "--checkpointing_steps", min(t["checkpoint_every"], steps),
        "--seed", seed,
    ]
    if args.arm == "control_adapter":
        switches.extend(["--trainable_modules", "control_adapter."])
    else:
        switches.extend(["--use_peft_lora", "--rank", t["rank"], "--network_alpha", t["alpha"],
                         "--target_name", ",".join(t["target_modules"])])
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
        if args.arm and not row["text"].strip():
            raise ValueError("本实验的每段训练录像都需要场景描述。")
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
    parser.add_argument("--arm", choices=["backbone_lora", "control_adapter", "staged"],
                        help="360 段实验的训练方案。直接组合只在生成时加载两份独立权重。")
    parser.add_argument("--camera", type=Path, help="分阶段训练时需要冻结的完整相机模块。")
    parser.add_argument("--seed", type=int,
                        help="指定训练种子。早期航拍实验使用 13 和 42，360 段实验使用 42。")
    parser.add_argument("--steps", type=int,
                        help="覆盖配置中的参数更新次数。短训练可以用 16 步估算耗时。")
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
    variants = recipe.get("variants", {})
    if (variants or args.arm) and args.arm not in variants:
        parser.error("请同时指定 --recipe reference/sekai360.toml 和对应的 --arm。")
    if (args.arm == "staged") != bool(args.camera):
        parser.error("staged 需要用 --camera 指定冻结的相机模块，其他分支请省略此参数。")
    if args.arm:
        recipe["train"].update(variants[args.arm])
    config = recipe["train"]
    world_size = config.get("world_size", 1)
    source = read_toml(ROOT / "reference/sources.toml")["videox"]
    trainer, program = camera_trainer(args.videox, source, args.arm, config)
    argv, steps = training_arguments(recipe, source, args)
    trainer_hash = "camera_trainer_sha256" if args.arm == "control_adapter" else "trainer_sha256"
    camera = args.camera.resolve() if args.camera else None
    run = {"upstream_revision": source["revision"], "upstream_sha256": source[trainer_hash],
           "arm": args.arm, "world_size": world_size, "temporal_weight": config.get("temporal_weight", 0.0),
           "camera": str(camera) if camera else None, "recipe_sha256": digest(args.recipe), "argv": argv}
    if args.dry_run:
        print(json.dumps(run, ensure_ascii=False, indent=2))
        return
    if int(os.environ.get("WORLD_SIZE", 1)) != world_size:
        parser.error(f"本配置需要 {world_size} 个训练进程。多卡训练请按运行指南用 torchrun 启动。")
    if world_size > 1:
        import torch
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    main_rank = int(os.environ.get("RANK", 0)) == 0
    check_training_inputs(args)
    run["frozen_camera_sha256"] = digest(camera) if camera else None
    run["manifest_sha256"] = digest(args.metadata)
    run["attention"] = os.environ.setdefault("VIDEOX_ATTENTION_TYPE", "SDPA")
    if main_rank:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chdir(args.videox)
    sys.path[:0] = [str(args.videox), str(trainer.parent)]
    sys.argv = [str(trainer), *argv]
    exec(program, {"__name__": "__main__", "__file__": str(trainer), "adapters": adapters,
                   "arm": args.arm, "world_size": world_size, "frozen_camera": camera,
                   "frozen_sha": run["frozen_camera_sha256"], "temporal_weight": run["temporal_weight"]})
    if not main_rank:
        return
    weights = args.out / f"checkpoint-{steps}.safetensors"
    print(f"已保存适配器 {weights.name}，SHA-256 为 {digest(weights)}。")


if __name__ == "__main__":
    main()
