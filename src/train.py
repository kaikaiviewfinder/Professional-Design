"""
毫米波安检违禁品检测 — 5组消融实验训练脚本
YOLOv5s / YOLOv8s / YOLOv8s+P2 / YOLOv8s+P2+CBAM / YOLOv8s+P2+CBAM+WIoU
"""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent  # 自动检测项目根目录
sys.path.insert(0, str(BASE / "src"))

from models.custom_modules import (
    register_custom_modules, patch_wiou_loss, convert_c2f_to_cbam
)
from ultralytics import YOLO
import torch
import yaml
import json

register_custom_modules()

# ==================== 配置 ====================
# 动态修正dataset.yaml中的路径（兼容Windows/Linux）
def fix_dataset_path():
    yaml_path = BASE / "configs" / "dataset.yaml"
    with open(yaml_path, "r") as f:
        cfg = yaml.safe_load(f)
    cfg["path"] = str(BASE / "datasets")
    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f)
    print(f"[config] dataset path set to: {cfg['path']}")

fix_dataset_path()

DATA_YAML = str(BASE / "configs" / "dataset.yaml")
PROJECT = str(BASE / "runs")
P2_YAML = str(BASE / "src/models/yolov8s_p2.yaml")

TRAIN_ARGS = dict(
    data=DATA_YAML,
    epochs=300,
    batch=16,
    imgsz=640,
    device=0,
    workers=4,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    warmup_momentum=0.8,
    cos_lr=True,
    close_mosaic=15,
    hsv_h=0.015,
    hsv_s=0.3,
    hsv_v=0.3,
    degrees=15.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mixup=0.1,
    copy_paste=0.1,
    patience=50,
    save=True,
    save_period=50,
    exist_ok=True,
    pretrained=True,
    verbose=True,
)


def train_exp1_yolov5s():
    """YOLOv5s 基线"""
    model = YOLO("yolov5s.pt")
    model.train(name="exp1_yolov5s", project=PROJECT, **TRAIN_ARGS)


def train_exp2_yolov8s():
    """YOLOv8s 基线"""
    model = YOLO("yolov8s.pt")
    model.train(name="exp2_yolov8s", project=PROJECT, **TRAIN_ARGS)


def train_exp3_yolov8s_p2():
    """YOLOv8s + P2检测头"""
    model = YOLO(P2_YAML).load("yolov8s.pt")
    model.train(name="exp3_yolov8s_p2", project=PROJECT, **TRAIN_ARGS)


def train_exp4_yolov8s_p2_cbam():
    """YOLOv8s + P2 + CBAM"""
    model = YOLO(P2_YAML).load("yolov8s.pt")
    convert_c2f_to_cbam(model)  # C2f → C2f_CBAM
    model.train(name="exp4_yolov8s_p2_cbam", project=PROJECT, **TRAIN_ARGS)


def train_exp5_yolov8s_p2_cbam_wiou():
    """YOLOv8s + P2 + CBAM + WIoU"""
    model = YOLO(P2_YAML).load("yolov8s.pt")
    convert_c2f_to_cbam(model)
    patch_wiou_loss()
    model.train(name="exp5_yolov8s_p2_cbam_wiou", project=PROJECT, **TRAIN_ARGS)


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}  "
          f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")

    train_exp1_yolov5s()
    train_exp2_yolov8s()
    train_exp3_yolov8s_p2()
    train_exp4_yolov8s_p2_cbam()
    train_exp5_yolov8s_p2_cbam_wiou()

    # 收集所有最佳权重到 results/ 目录
    results_dir = BASE / "results"
    results_dir.mkdir(exist_ok=True)
    summary = {}

    for exp_name in ["exp1_yolov5s", "exp2_yolov8s", "exp3_yolov8s_p2",
                       "exp4_yolov8s_p2_cbam", "exp5_yolov8s_p2_cbam_wiou"]:
        best_pt = list((BASE / "runs" / "detect").glob(f"{exp_name}*/weights/best.pt"))
        if best_pt:
            import shutil
            dst = results_dir / f"{exp_name}_best.pt"
            shutil.copy2(best_pt[0], dst)
            summary[exp_name] = str(dst)

    # 存汇总
    import json
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  All done!")
    print(f"  Weights: {results_dir}/")
    print(f"  To push results: git add results/ && git commit -m 'results' && git push")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
