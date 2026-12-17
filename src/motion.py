"""跟踪画面特征点，测量屏幕上的运动速度。可用 VGGT 的位姿和内参估算抵消转向后的向外扩张速度。"""
import argparse
import json
from pathlib import Path

import numpy as np

# 跟踪与 VGGT 的工作尺寸一致，输出统一换回原视频的像素和秒。
SIZE = (518, 294)
SCALE = np.array([1024, 576]) / SIZE
CENTER = np.array(SIZE) / 2


def track(prev, cur):
    import cv2 as cv

    points = cv.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=8, blockSize=5)
    if points is None:
        return None
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 30, 0.01))
    forward, ok, _ = cv.calcOpticalFlowPyrLK(prev, cur, points, None, **options)
    reverse, back, _ = cv.calcOpticalFlowPyrLK(cur, prev, forward, None, **options)
    a, b = points[:, 0], forward[:, 0]
    valid = ((ok[:, 0] == 1) & (back[:, 0] == 1) & (np.linalg.norm(reverse[:, 0] - a, axis=1) <= 1)
             & (b >= 0).all(axis=1) & (b <= np.array(SIZE) - 1).all(axis=1))
    if valid.sum() < 12:
        return None
    return a[valid] - CENTER, b[valid] - CENTER


def radial_speed(a, b, relative, focal):
    """将第二帧的视线转回第一帧，只保留距中心至少 128 像素的径向运动。"""
    rays = np.column_stack([b / focal, np.ones(len(b))]) @ relative.T
    corrected = rays[:, :2] / np.maximum(rays[:, 2:], 1e-6) * focal
    radius = np.linalg.norm(a * SCALE, axis=1)
    outer = radius >= 128
    if not outer.any():
        return None
    dot = np.sum((corrected - a) * SCALE * a * SCALE, axis=1)
    return float(np.median(dot[outer] / radius[outer]))


def measure(video, w2c=None, intrinsics=None):
    import cv2 as cv

    if (w2c is None) != (intrinsics is None):
        raise ValueError("估算扩张速度需要同时提供位姿和内参。")
    if w2c is not None:
        if w2c.shape not in ((41, 3, 4), (41, 4, 4)) or intrinsics.shape != (41, 3, 3):
            raise ValueError("请提供 41 帧的位姿和内参。")
        if not np.allclose(intrinsics[:, :2, 2], CENTER):
            raise ValueError("内参的主点与 518 × 294 工作画幅不一致。")
        u, _, vt = np.linalg.svd(w2c[:, :3, :3].astype(float))
        rotation = u @ vt
        focal = np.median(intrinsics[:, [0, 1], [0, 1]], axis=0)
    speeds, expansion = [], []
    cap = cv.VideoCapture(str(video))
    try:
        if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS) - 24) > 0.001:
            raise ValueError("请使用 24 fps 的实验视频。")
        for i in range(121):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (576, 1024):
                raise ValueError(f"第 {i} 帧缺失或尺寸有误，应为 1024 × 576。")
            cur = cv.resize(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), SIZE, interpolation=cv.INTER_AREA)
            if i:
                pair = track(prev, cur)
                if pair is not None:
                    a, b = pair
                    speeds.append(np.median(np.linalg.norm((b - a) * SCALE, axis=1)))
            prev = cur
            if w2c is not None and i % 3 == 0:
                if i:
                    pair = track(previous_pose, cur)
                    if pair is not None:
                        j = i // 3
                        value = radial_speed(*pair, rotation[j - 1] @ rotation[j].T, focal)
                        if value is not None:
                            expansion.append(value)
                previous_pose = cur
        if cap.grab():
            raise ValueError("输入超过 121 帧，请先截取与轨迹一致的片段。")
    finally:
        cap.release()
    return {"speed_px_s": float(np.median(speeds) * 24) if speeds else None,
            "usable_pairs": len(speeds),
            "expansion_px_s": float(np.median(expansion) * 8) if expansion else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--w2c", type=Path, help="VGGT 估计的 41 帧世界到相机矩阵。")
    parser.add_argument("--intrinsics", type=Path, help="相同 41 帧的内参矩阵。")
    args = parser.parse_args()
    result = measure(args.video, np.load(args.w2c, allow_pickle=False) if args.w2c else None,
                     np.load(args.intrinsics, allow_pickle=False) if args.intrinsics else None)
    print(json.dumps(result, allow_nan=False, indent=2))
