"""相机模块的完整替换、训练范围检查和按分支保存的权重。"""
from pathlib import Path

from settings import digest

CAMERA_KEYS = {
    f"control_adapter.{layer}.{param}"
    for layer in ("conv", "residual_blocks.0.conv1", "residual_blocks.0.conv2")
    for param in ("weight", "bias")
}


def check_pair(lora, camera):
    """分阶段 LoRA 依赖训练时冻结的相机模块。独立 LoRA 可单用或直接组合。"""
    from safetensors import safe_open

    if lora is None:
        return
    with safe_open(str(lora), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    expected = meta.get("frozen_camera_sha256")
    if meta.get("arm") == "staged" or expected:
        if not camera or not expected or digest(camera) != expected:
            raise ValueError("分阶段 LoRA 需要配套的相机权重，请用 --camera 指定训练时冻结的文件。")


def install_camera(model, path):
    from safetensors.torch import load_file

    state = load_file(str(path), device="cpu")
    if set(state) != CAMERA_KEYS:
        raise ValueError("相机权重必须完整包含 control_adapter 的六个张量。")
    layer = model.control_adapter
    layer.load_state_dict({k.removeprefix("control_adapter."): w for k, w in state.items()}, strict=True)
    layer.requires_grad_(False)


def temporal_loss(noisy, velocity, sigma, clean, mask):
    """估计干净潜变量，保留已知首帧，再比较相邻时刻的变化。"""
    import torch

    estimate = noisy.float() - sigma.float() * velocity.float()
    clean = clean.float()
    prediction = torch.where(mask.bool(), estimate, clean)
    return (prediction.diff(dim=2) - clean.diff(dim=2)).abs().mean()


def check_training(arm, model, optimizer):
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if len(ids) != len(trainable) or set(ids) != {id(p) for p in trainable.values()}:
        raise ValueError("优化器中的参数和实际解冻的参数不一致。")
    if arm == "control_adapter":
        if (set(trainable) != CAMERA_KEYS or sum(p.numel() for p in trainable.values()) != 245376000
                or any(str(p.dtype) != "torch.float32" for p in trainable.values())):
            raise ValueError("请核对相机模块的名称、参数数量和训练精度。")
    elif not trainable or any("lora_" not in k or "control_adapter" in k for k in trainable):
        raise ValueError("主干训练只能更新 LoRA 参数。")
    return trainable


def save_branch(arm, accelerator, transformer, optimizer, output, step, frozen_sha):
    """不把基座模型、优化器状态或重复的相机模块写入适配器。"""
    import torch
    from safetensors.torch import save_file

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        model = accelerator.unwrap_model(transformer)
        tensors = check_training(arm, model, optimizer)
        if arm != "control_adapter":
            from peft import get_peft_model_state_dict
            tensors = get_peft_model_state_dict(model)
        state = {k: v.detach().float().cpu().contiguous() for k, v in tensors.items()}
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise FloatingPointError("权重含有非有限数值。")
        meta = {"arm": arm, "step": str(step)}
        if arm == "staged":
            meta["frozen_camera_sha256"] = frozen_sha
        path = Path(output) / f"checkpoint-{step}.safetensors"
        temp = path.with_suffix(".writing")
        save_file(state, str(temp), metadata=meta)
        temp.replace(path)
    accelerator.wait_for_everyone()
