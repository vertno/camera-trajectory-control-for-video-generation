"""按机位复算 360 段训练实验的五组结果。只使用 Python 标准库。"""
import argparse
import csv
import math
import statistics
import sys

from settings import ROOT

RESULTS = ROOT / "results/sekai360"
ARMS = ("base", "backbone_lora", "control_adapter", "combined", "staged")
SCOPES = ("all", "walking", "drone", "calibrated")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"{row['clip']} 的 {key} 不是有限数。")
    return value


def pair(reference, scores, test):
    """先对齐全部五组再筛子集，避免某个方法单独丢弃难例。"""
    expected = {r["clip"]: (str(i), r["kind"], r["site"]) for i, r in enumerate(test, 1)}
    if len(expected) != len(test):
        raise ValueError("测试清单含重复机位。")
    groups = {clip: {} for clip in expected}
    for row in reference + scores:
        clip = row["clip"]
        arm = row.get("arm", "original")
        if expected.get(clip) != (row["sample"], row["kind"], row["site"]):
            raise ValueError(f"编号、视角或地点与测试清单不符，片段 {clip}。")
        if arm in groups[clip] or arm not in (*ARMS, "original"):
            raise ValueError(f"重复或未知的条件 {clip} / {arm}。")
        if not 0 <= int(row["usable_pairs"]) <= 120 or number(row, "speed_px_s") < 0:
            raise ValueError(f"帧对数或速度异常，片段 {clip}。")
        groups[clip][arm] = row

    for clip, group in groups.items():
        if set(group) != {"original", *ARMS}:
            raise ValueError(f"{clip} 缺少原片或某组生成结果。")
        if len({group[arm]["generation_seed"] for arm in ARMS}) != 1:
            raise ValueError(f"{clip} 使用了不同的生成种子。")
        ref = group["original"]
        valid = (number(ref, "nrmse") <= 0.5
                 and number(ref, "reverse_translation") - number(ref, "nrmse") >= 0.2
                 and number(ref, "rotation_deg_mean") < min(10, number(ref, "static_rotation_deg")))
        if int(ref["calibration_pass"]) != int(valid):
            raise ValueError(f"原片校验标记与测量值不一致，片段 {clip}。")
    return list(groups.values())


def speed_ok(group):
    return (all(int(row["usable_pairs"]) >= 96 for row in group.values())
            and number(group["original"], "speed_px_s") > 0)


def summarize(groups, scope):
    if scope not in SCOPES:
        raise ValueError(scope)
    subset = [g for g in groups if scope == "all" or g["original"]["kind"] == scope
              or (scope == "calibrated" and g["original"]["calibration_pass"] == "1")]
    speeds = [g for g in subset if speed_ok(g)]
    for arm in ARMS:
        def avg(key):
            return statistics.mean(number(g[arm], key) for g in subset)

        pairs = [(number(g[arm], "speed_px_s"), number(g["original"], "speed_px_s")) for g in speeds]
        ratios = [v / ref for v, ref in pairs]
        yield dict(scope=scope, arm=arm, n=len(subset), nrmse=avg("nrmse"),
                   rotation_deg=avg("rotation_deg_mean"), reprojection=avg("consistency_score"),
                   mvcs=avg("mvcs"), n_motion=len(speeds),
                   median_speed_ratio=statistics.median(ratios) if ratios else None,
                   median_absolute_speed_error=statistics.median(abs(v-ref) for v, ref in pairs) if pairs else None,
                   within_half_to_double=sum(0.5 <= x <= 2 for x in ratios))


def load_paired():
    test = [r for r in read_rows(ROOT / "reference/sekai360.csv") if r["split"] == "test"]
    return pair(read_rows(RESULTS / "calibration.csv"), read_rows(RESULTS / "per_video.csv"), test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=SCOPES, help="只汇总选定的视角或原片通过校验的子集。")
    parser.add_argument("--csv", action="store_true", help="输出与 summary.csv 相同的列，默认包含全部子集。")
    args = parser.parse_args()
    groups = load_paired()
    scopes = [args.scope] if args.scope else (SCOPES if args.csv else ["all"])
    rows = [row for scope in scopes for row in summarize(groups, scope)]
    if args.csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return

    print(f"{rows[0]['scope']}    轨迹和场景一致性 {rows[0]['n']} 段    画面速度 {rows[0]['n_motion']} 段")
    print("生成条件           平移误差   朝向(°)   重投影误差    MVCS    速度比   速度绝对误差(px/s)")
    for row in rows:
        motion = (f"{row['median_speed_ratio']:8.3f} {row['median_absolute_speed_error']:12.1f}"
                  if row["n_motion"] else "    无可用机位")
        print(f"{row['arm']:<18} {row['nrmse']:7.4f} {row['rotation_deg']:9.2f}"
              f" {row['reprojection']:11.4f} {row['mvcs']:8.4f} {motion}")


if __name__ == "__main__":
    main()
