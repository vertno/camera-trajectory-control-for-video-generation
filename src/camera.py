"""让画面和位姿用同一个时钟，并把两条轨迹放到同一台起始相机下比较。"""
import numpy as np


def frame_indices(count, source_fps, fps):
    """输出第 j 帧取距离 j/fps 最近的源帧。遇到半帧时向后取。"""
    if not (count >= 2 and 0 < fps <= source_fps):
        raise ValueError("至少需要两帧，输出帧率须在零与源帧率之间。")
    j = np.arange(count, dtype=np.int64)
    return (2 * j * source_fps + fps) // (2 * fps)


def rigid_matrices(values):
    """接受 N×3×4 或 N×4×4 的刚体位姿，统一成齐次矩阵。"""
    poses = np.asarray(values, dtype=np.float64)
    if poses.ndim != 3 or len(poses) < 2 or poses.shape[1:] not in ((3, 4), (4, 4)):
        raise ValueError("期望至少两帧位姿，每帧为 3×4 或 4×4 矩阵。")
    if not np.isfinite(poses).all():
        raise ValueError("位姿含有缺失或无穷数值。")
    if poses.shape[1] == 3:
        last = np.broadcast_to([0., 0., 0., 1.], (len(poses), 1, 4))
        poses = np.concatenate([poses, last], axis=1)
    rot = poses[:, :3, :3]
    if not (np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5)
            and np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-3)
            and np.allclose(np.linalg.det(rot), 1, atol=1e-3)):
        raise ValueError("位姿不满足刚体变换条件；请检查矩阵方向、坐标轴和单位。")
    return poses


def sekai_rows(npz, indices):
    """Sekai 使用相机到世界的矩阵，VideoX-Fun 每行需要世界到相机的矩阵。"""
    with np.load(npz, allow_pickle=False) as source:
        cam_to_world = rigid_matrices(source["extrinsic"])
        intrinsics = np.asarray(source["intrinsic"], dtype=np.float64)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("此入口需要一组全片共用的 3×3 归一化相机内参。")
    if indices[-1] >= len(cam_to_world):
        raise ValueError("位姿的长度不足以覆盖所选的视频帧。")
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    if fx <= 0 or fy <= 0 or not np.allclose(intrinsics, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]):
        raise ValueError("需要正焦距、无倾斜的针孔相机内参。")
    w2c = np.linalg.inv(cam_to_world[indices])[:, :3].reshape(-1, 12)
    return np.column_stack((np.arange(len(indices)), np.tile([fx, fy, cx, cy, 0, 0], (len(indices), 1)), w2c))


def half_distance(rows):
    """将世界坐标中的相机中心移到它与起点的中点，保持内参和朝向不变。"""
    result = rows.astype(np.float64, copy=True)
    extrinsics = result[:, 7:].reshape(-1, 3, 4)
    rotation = extrinsics[:, :, :3]
    centers = -np.linalg.solve(rotation, extrinsics[:, :, 3:])
    extrinsics[:, :, 3:] = -rotation @ ((centers + centers[:1]) / 2)
    return result


def save_camera_rows(path, rows, precision=11):
    with path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write("\n")  # 上游读取器把第一行当作表头跳过。
        np.savetxt(handle, rows, fmt=["%d"] + [f"%.{precision}g"] * 18)


def read_camera_rows(path):
    with path.open(encoding="utf-8-sig") as handle:
        handle.readline()  # 与 VideoX-Fun 一样，第一行留给表头。
        rows = np.loadtxt(handle, ndmin=2)
    if rows.shape[1] != 19 or not np.array_equal(rows[:, 0], np.arange(len(rows))):
        raise ValueError("轨迹第一行留作表头，随后每行应有 19 列，帧号从 0 连续递增。")
    if not np.isfinite(rows).all():
        raise ValueError("轨迹中有非有限数值。")
    return rows


def relative(w2c):
    poses = rigid_matrices(w2c).copy()
    # 估姿器输出 float32；把旋转投回 SO(3)，避免舍入误差放大到角度上。
    u, _, vt = np.linalg.svd(poses[:, :3, :3])
    poses[:, :3, :3] = u @ vt
    return poses[0] @ np.linalg.inv(poses)


def sample_for_scoring(total, count):
    if not (2 <= count <= total) or (total - 1) % (count - 1):
        raise ValueError("评分帧须等间隔，并同时包含首帧和末帧。")
    return np.arange(0, total, (total - 1) // (count - 1))


def compare(ground_truth, prediction):
    """输入为两组世界到相机的矩阵。两条轨迹都在各自首帧的坐标系中度量。"""
    truth, pred = relative(ground_truth)[1:], relative(prediction)[1:]
    if truth.shape != pred.shape:
        raise ValueError("预测与目标的评分帧数不一致。")
    g, p = truth[:, :3, 3], pred[:, :3, 3]
    span, power = float(np.linalg.norm(g)), float(np.sum(p * p))
    if span <= 1e-8:
        raise ValueError("目标轨迹没有平移，无法作为本指标的分母。")
    scale = max(0.0, float(np.sum(g * p)) / power) if power > 1e-12 else 0.0
    cos_theta = (np.einsum("nij,nij->n", truth[:, :3, :3], pred[:, :3, :3]) - 1) / 2
    degrees = np.rad2deg(np.arccos(np.clip(cos_theta, -1, 1)))
    return {
        "nrmse": float(np.linalg.norm(scale * p - g) / span),
        "rotation_deg_mean": float(degrees.mean()),
        "fitted_scale": scale,
    }
