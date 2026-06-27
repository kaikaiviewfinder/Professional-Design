"""
毫米波安检违禁品检测 — 模型评估与对比
5组实验：YOLOv5s / YOLOv8s / YOLOv8s+P2 / YOLOv8s+P2+CBAM / YOLOv8s+P2+CBAM+WIoU
"""
import sys
from pathlib import Path

BASE = Path(r"D:\Software\PyCharm\Project_Deep Learning\Professional Design")
sys.path.insert(0, str(BASE / "src"))

from models.custom_modules import register_custom_modules, patch_wiou_loss
from ultralytics import YOLO
import torch
import numpy as np
import json

register_custom_modules()

DATA_YAML = str(BASE / "configs" / "dataset.yaml")
RUNS_DIR = BASE / "runs"


def evaluate_model(name, weights_path, use_wiou=False):
    """评估单个模型"""
    print(f"\n{'─'*50}")
    print(f"  Evaluating: {name}")
    print(f"  Weights: {weights_path}")

    if use_wiou:
        patch_wiou_loss()

    model = YOLO(weights_path)
    results = model.val(data=DATA_YAML, split="test", verbose=False)

    metrics = {
        "name": name,
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "f1": float(2 * results.box.mp * results.box.mr / (results.box.mp + results.box.mr + 1e-8)),
    }

    # 每个类别的AP
    if hasattr(results.box, 'ap_class_index'):
        for i, cls_id in enumerate(results.box.ap_class_index):
            metrics[f"AP50_cls{cls_id}"] = float(results.box.ap50[i])

    return metrics


def find_best_weights():
    """在runs目录下找每个实验的best.pt"""
    experiments = {
        "exp1_yolov5s": False,
        "exp2_yolov8s": False,
        "exp3_yolov8s_p2": False,
        "exp4_yolov8s_p2_cbam": False,
        "exp5_yolov8s_p2_cbam_wiou": True,
    }

    weights_map = {}
    for exp_name, use_wiou in experiments.items():
        candidates = []
        # 搜索所有可能的路径模式
        for pattern in [
            f"{exp_name}*/weights/best.pt",
            f"detect/{exp_name}*/weights/best.pt",
            f"**/{exp_name}*/weights/best.pt",
        ]:
            candidates.extend(RUNS_DIR.glob(pattern))

        if candidates:
            weights_map[exp_name] = (str(candidates[-1]), use_wiou)
            print(f"  Found: {exp_name} -> {candidates[-1]}")
        else:
            print(f"  WARNING: No weights found for {exp_name}")

    return weights_map


def print_comparison(all_metrics):
    """打印对比表格"""
    print(f"\n{'='*80}")
    print("  模型对比结果")
    print(f"{'='*80}")

    header = f"{'Model':<30} {'mAP@50':>8} {'mAP@50:95':>10} {'P':>8} {'R':>8} {'F1':>8}"
    print(header)
    print("-" * 80)

    for m in sorted(all_metrics, key=lambda x: x["mAP50"], reverse=True):
        line = (
            f"{m['name']:<30} {m['mAP50']:>8.4f} {m['mAP50_95']:>10.4f} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f}"
        )
        print(line)

    print("-" * 80)

    # 相对于YOLOv5s的改进
    baseline = next((m for m in all_metrics if "yolov5s" in m["name"].lower()), None)
    if baseline:
        print(f"\n  Improvement over YOLOv5s baseline (mAP@50={baseline['mAP50']:.4f}):")
        for m in all_metrics:
            gain = m["mAP50"] - baseline["mAP50"]
            print(f"    {m['name']:<30}: {gain:+.4f} ({gain/baseline['mAP50']*100:+.1f}%)")


def main():
    print(" 毫米波安检违禁品检测 — 模型评估")

    # 查找权重
    print("\n[1] Searching for trained weights...")
    weights_map = find_best_weights()

    if not weights_map:
        print("\nERROR: 未找到训练好的权重文件。请先运行 train.py")
        print(f"检查目录: {RUNS_DIR}")
        return

    # 评估每个模型
    print("\n[2] Evaluating models...")
    all_metrics = []
    for exp_name, (weights_path, use_wiou) in weights_map.items():
        if Path(weights_path).exists():
            metrics = evaluate_model(exp_name, weights_path, use_wiou)
            all_metrics.append(metrics)
        else:
            print(f"  SKIP {exp_name}: weights not found at {weights_path}")

    # 打印对比
    print_comparison(all_metrics)

    # 保存结果
    results_path = BASE / "runs" / "comparison_results.json"
    with open(results_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
