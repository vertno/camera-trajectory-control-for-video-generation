"""从 Sekai 的原始录像和相机记录生成时间对齐的视频、首帧、相机轨迹和样本清单。"""
import argparse
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

from camera import frame_indices, half_distance, read_camera_rows, save_camera_rows, sekai_rows
from settings import DEFAULT_RECIPE, ROOT, digest, read_toml


def prepare_clip(row, raw, work, video, ffmpeg):
    import cv2

    clip = row["clip"]
    if Path(clip).name != clip or not clip or clip in {".", ".."}:
        raise ValueError(f"片段 ID 不能包含路径：{clip}")
    if row.get("kind") in {"drone", "walking"}:
        folder = raw / ("sekai-game-" + row["kind"])
        if folder.is_dir():
            raw = folder
    movie, poses = raw / (clip + ".mp4"), raw / (clip + ".npz")
    for path, key in [(movie, "video_sha256"), (poses, "pose_sha256")]:
        expected = row.get(key)
        if expected and digest(path) != expected:
            raise ValueError(f"原始文件校验值不符：{path}")
    indices = frame_indices(video["frames"], video["source_fps"], video["fps"])
    source = cv2.VideoCapture(str(movie))
    try:
        if not source.isOpened() or abs(source.get(cv2.CAP_PROP_FPS) - video["source_fps"]) > 0.02:
            raise ValueError(f"录像打不开或源帧率不符：{movie}")
        if source.get(cv2.CAP_PROP_FRAME_COUNT) <= indices[-1]:
            raise ValueError(f"录像太短，无法取到源帧 {indices[-1]}：{movie}")
    finally:
        source.release()
    rows = sekai_rows(poses, indices)
    save_camera_rows(work / (clip + ".txt"), rows)
    if row["split"] in {"dev", "test"}:
        static = rows.copy()
        static[:, 1:] = rows[0, 1:]
        save_camera_rows(work / (clip + ".static.txt"), static)
    width, height, fps = video["width"], video["height"], video["fps"]
    selected = "+".join(f"eq(n\\,{i})" for i in indices)
    filters = f"select={selected},scale={width}:{height}:flags=area,setsar=1,settb=expr=1/{fps},setpts=N"
    target = work / (clip + ".mp4")
    threads = str(video.get("encoding_threads", 1))
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-filter_threads", "1", "-threads", threads,
                    "-i", str(movie), "-map", "0:v:0", "-map_metadata", "-1", "-an", "-sn", "-dn",
                    "-vf", filters, "-r", str(fps), "-fps_mode", "cfr", "-frames:v", str(len(rows)),
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", threads, "-crf", "16",
                    "-preset", "veryfast", "-movflags", "+faststart", str(target)], check=True)
    decoded = cv2.VideoCapture(str(target))
    try:
        ok, first = decoded.read()
        if not ok or first.shape[:2] != (height, width) or abs(decoded.get(cv2.CAP_PROP_FPS) - fps) > 0.02:
            raise ValueError(f"转码结果的尺寸或帧率不符：{clip}")
        if not cv2.imwrite(str(work / (clip + ".png")), first):
            raise OSError(f"无法写入首帧：{clip}")
        if not all(decoded.grab() for _ in range(1, len(rows))) or decoded.grab():
            raise ValueError(f"转码后的视频和轨迹长度不同：{clip}")
    finally:
        decoded.release()
    return dict(file_path=target.name, control_file_path=clip + ".txt", text=row["prompt"],
                type="video", width=width, height=height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True,
                        help="原始素材所在的目录。程序按片段编号读取同名的 MP4 录像和 NPZ 相机文件。")
    parser.add_argument("--out", type=Path, required=True,
                        help="为转码视频、首帧、相机轨迹和清单创建的输出目录。须使用新目录。")
    parser.add_argument("--splits", type=Path, help="覆盖实验配置中的 CSV 片单。")
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE,
                        help="指定包含画幅、帧数和帧率的 TOML 配置，默认使用 reference/experiment.toml。")
    parser.add_argument("--split", choices=["train", "dev", "test"],
                        help="只处理指定分组的录像。省略时处理片单中的全部分组。")
    parser.add_argument("--clip", action="append",
                        help="按片段编号选择原片。选择多个片段时可重复使用此选项。")
    parser.add_argument("--half-distance", action="store_true",
                        help="另存平移减半的 .half.txt 轨迹，用于检验模型对位移幅度的响应。")
    parser.add_argument("--ffmpeg", default="ffmpeg",
                        help="指定 FFmpeg 可执行文件的路径，默认使用系统搜索路径中的 ffmpeg。")
    args = parser.parse_args()
    video = read_toml(args.recipe)["video"]
    splits_path = args.splits or (args.recipe.parent / video["splits"] if "splits" in video
                                  else ROOT / "reference/splits.csv")
    with splits_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if not args.split or r["split"] == args.split]
    if args.clip:
        chosen = set(args.clip)
        rows = [r for r in rows if r["clip"] in chosen]
        if chosen != {r["clip"] for r in rows}:
            parser.error("有片段不在所选清单或分组中。")
    if not rows or len({r["clip"] for r in rows}) != len(rows):
        parser.error("清单为空或片段 ID 重复。")
    if any(r["split"] not in {"train", "dev", "test"} for r in rows):
        parser.error("清单中的 split 应为 train、dev 或 test。")
    destination = args.out.resolve()
    if destination.exists():
        parser.error("输出目录已存在，请为本次选择另取目录名。")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp) / "prepared"
        work.mkdir()
        splits = {}
        for row in rows:
            sample = prepare_clip(row, args.raw, work, video, args.ffmpeg)
            if args.half_distance:
                poses = read_camera_rows(work / sample["control_file_path"])
                save_camera_rows(work / (row["clip"] + ".half.txt"), half_distance(poses), precision=14)
            splits.setdefault(row["split"], []).append(sample)
        for name, records in splits.items():
            (work / f"{name}.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
        os.rename(work, destination)
    print(f"已在 {destination} 写入 {len(rows)} 段视频、首帧和对应轨迹。")


if __name__ == "__main__":
    main()
