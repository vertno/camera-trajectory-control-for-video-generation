"""按游戏原片配对各实验条件的逐视频评分，计算平移误差的平均值和微调后有所改善的原片数。"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from settings import ROOT


def summarize(rows, split="test", noise=101, seeds=None):
    rows = [r for r in rows if r["split"] == split and int(r["generation_seed"]) == noise]
    if seeds is None:
        seeds = sorted({int(r["training_seed"]) for r in rows if r["model"] == "lora"})
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("无法确定训练种子，或者种子重复。")
    groups = {}
    for row in rows:
        arm, condition = row["model"], row["condition"]
        if arm not in {"base", "lora"} or condition not in {"moving", "static"}:
            raise ValueError(f"未识别的模型或相机条件：{arm}，{condition}")
        seed = int(row["training_seed"]) if arm == "lora" else None
        if (arm == "lora" and seed not in seeds) or (arm == "base" and condition != "moving"):
            continue
        key = (arm, condition, seed)
        group = groups.setdefault(row["clip"], {})
        if key in group:
            raise ValueError(f"同一原片、条件和种子出现了两次：{row['clip']}，{key}")
        score = float(row["nrmse"])
        if not math.isfinite(score) or score < 0:
            raise ValueError("误差必须是非负有限数。")
        group[key] = score
    if not groups:
        raise ValueError("该分组与生成种子下没有可比较的记录。")
    has_static = any(("lora", "static", s) in group for group in groups.values() for s in seeds)
    base_scores, moving_scores, static_scores = [], [], []
    for clip, group in groups.items():
        try:
            base_scores.append(group["base", "moving", None])
            moving_scores.append(statistics.mean(group["lora", "moving", s] for s in seeds))
            if has_static:
                static_scores.append(statistics.mean(group["lora", "static", s] for s in seeds))
        except KeyError as missing:
            raise ValueError(f"片段 {clip} 缺少配对条件 {missing}，无法按相同条件取平均。") from missing
    base, moving = statistics.mean(base_scores), statistics.mean(moving_scores)
    return dict(clips=len(groups), seeds=seeds, base=base, moving=moving,
                static=statistics.mean(static_scores) if has_static else None,
                relative_reduction_pct=100 * (base - moving) / base if base else None,
                improved=sum(m < b for m, b in zip(moving_scores, base_scores)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "results/per_video.csv",
                        help="选择要汇总的逐视频评分表，默认读取 results/per_video.csv。")
    parser.add_argument("--split", default="test",
                        help="选择要汇总的分组。默认值 test 对应测试集，dev 对应开发集。")
    parser.add_argument("--noise", type=int, default=101,
                        help="只汇总使用指定生成种子的视频。参考实验的生成种子为 101。")
    parser.add_argument("--seeds", type=int, nargs="+",
                        help="选择参与比较的 LoRA 训练种子。例如，--seeds 13 只比较基座和用种子 13 训练的适配器。")
    args = parser.parse_args()
    with args.scores.open(encoding="utf-8-sig", newline="") as handle:
        result = summarize(csv.DictReader(handle), args.split, args.noise, args.seeds)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
