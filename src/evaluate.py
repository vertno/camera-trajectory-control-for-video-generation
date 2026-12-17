"""比较生成视频中的相机运动与目标轨迹。可用 VGGT 从视频估计机位，也可在 CPU 上对已有的估计矩阵重新评分。"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from camera import compare, read_camera_rows, sample_for_scoring
from settings import DEFAULT_RECIPE, read_toml


def estimate_video(video, vggt, weights, indices, spec, ffmpeg):
    import torch
    from PIL import Image

    sys.path.insert(0, str(vggt.resolve()))
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(video), "-map", "0:v:0",
                        "-fps_mode", "passthrough", "-threads", "2", str(Path(tmp) / "%05d.png")], check=True)
        files = sorted(Path(tmp).glob("*.png"))
        if len(files) != spec["frames"]:
            raise ValueError(f"应有 {spec['frames']} 帧，实际解出了 {len(files)} 帧。")
        with Image.open(files[0]) as first:
            if first.size != (spec["width"], spec["height"]):
                raise ValueError("视频分辨率与本次配置不同，请先核对输入。")
        frames = load_and_preprocess_images([str(files[i]) for i in indices], mode="crop")[None].to("cuda")
    model = VGGT()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.to("cuda").eval()
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens, _ = model.aggregator(frames)
        pose = model.camera_head(tokens)[-1]
        extrinsics, intrinsics = pose_encoding_to_extri_intri(pose, frames.shape[-2:])
    return extrinsics[0].float().cpu().numpy(), intrinsics[0].float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True,
                        help="指定游戏记录的运动轨迹。为固定机位对照评分时也使用同一条原航线。")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--w2c", type=Path,
                       help="从 NPY 文件读取已估计的相机位姿。矩阵须按评分时刻排列，方向为世界坐标到相机坐标。")
    group.add_argument("--video", type=Path,
                       help="从指定的 MP4 视频估计相机位姿，需要同时提供 VGGT 源码和权重。")
    parser.add_argument("--vggt", type=Path,
                        help="指定视频估姿所用的 VGGT 源码根目录。")
    parser.add_argument("--weights", type=Path,
                        help="指定与 VGGT 源码配套的 model.pt 权重文件。")
    parser.add_argument("--save-w2c", type=Path,
                        help="将从视频估计的位姿矩阵另存为新的 NPY 文件，以便在 CPU 上复算。")
    parser.add_argument("--save-intrinsics", type=Path, help="保存每帧估计的内参，供 motion.py 抵消转向。")
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE,
                        help="从指定的 TOML 文件读取视频尺寸和取样帧数，默认使用 reference/experiment.toml。")
    parser.add_argument("--frames", type=int,
                        help="指定等间隔取样的帧数，包含首尾两帧。参考实验从 121 帧中取 41 帧。")
    parser.add_argument("--ffmpeg", default="ffmpeg",
                        help="指定解码输入视频所用的 FFmpeg 可执行文件，默认使用系统搜索路径中的 ffmpeg。")
    args = parser.parse_args()
    recipe = read_toml(args.recipe)
    rows = read_camera_rows(args.target)
    if len(rows) != recipe["video"]["frames"]:
        parser.error("目标轨迹与配置里的视频帧数不一致。")
    count = args.frames if args.frames is not None else recipe["evaluation"]["frames"]
    indices = sample_for_scoring(len(rows), count)
    if args.video:
        if not args.vggt or not args.weights:
            parser.error("从视频估姿需要同时指定 --vggt 与 --weights。")
        outputs = [p.resolve() for p in (args.save_w2c, args.save_intrinsics) if p]
        if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
            parser.error("请为位姿和内参分别指定尚不存在的文件。")
        estimated, intrinsics = estimate_video(args.video, args.vggt, args.weights, indices, recipe["video"], args.ffmpeg)
    else:
        if args.save_w2c or args.save_intrinsics:
            parser.error("只有从视频重新估姿时可以另存位姿和内参。")
        estimated = np.load(args.w2c, allow_pickle=False)
        intrinsics = None
    result = compare(rows[indices, 7:].reshape(-1, 3, 4), estimated)
    for path, matrix in ((args.save_w2c, estimated), (args.save_intrinsics, intrinsics)):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                np.save(handle, matrix, allow_pickle=False)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
