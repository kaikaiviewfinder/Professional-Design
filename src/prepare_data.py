"""
数据准备：合并新旧数据集，划分train/val/test (7:1.5:1.5)
保持前后视角配对在同一划分中，按类别分层抽样
"""
import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

random.seed(42)

# 路径配置
BASE = Path(r"D:\Software\PyCharm\Project_Deep Learning\Professional Design")
OLD_DATA = BASE / "2512_all_split_datasets_cls4"
NEW_DATA = BASE / "2604_new_datasets"
OUTPUT = BASE / "datasets"

# 类别映射
CLASS_NAMES = {0: "lighter", 1: "knife", 2: "phone", 3: "cigarette_case"}


def collect_labeled_samples(data_dir, source_name):
    """收集所有有标签的图像"""
    samples = []
    labels_dir = data_dir / "labels"
    images_dir = data_dir / "images"

    if not labels_dir.exists():
        print(f"  [{source_name}] labels目录不存在: {labels_dir}")
        return samples

    for label_file in labels_dir.glob("*.txt"):
        # 对应的图像文件
        stem = label_file.stem
        img_bmp = images_dir / f"{stem}.bmp"

        if not img_bmp.exists():
            continue

        # 读取标签获取类别
        classes_in_img = set()
        with open(label_file, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    cls_id = int(line.split()[0])
                    classes_in_img.add(cls_id)

        samples.append({
            "stem": stem,
            "label_path": str(label_file),
            "image_path": str(img_bmp),
            "classes": classes_in_img,
            "source": source_name,
        })

    return samples


def get_pair_key(stem):
    """提取文件名的配对key：去掉 _f/_b 后缀"""
    if stem.endswith("_f") or stem.endswith("_b"):
        return stem[:-2]
    return stem


def split_dataset(samples, train_ratio=0.7, val_ratio=0.15):
    """按类别分层 + 保持配对的原则划分数据集"""
    # 按配对key分组
    pairs = defaultdict(list)
    for s in samples:
        key = get_pair_key(s["stem"])
        pairs[key].append(s)

    # 确定每个配对的主要类别（用所有图像中的类别并集）
    pair_info = {}
    for key, items in pairs.items():
        all_classes = set()
        for item in items:
            all_classes.update(item["classes"])
        pair_info[key] = {
            "items": items,
            "classes": all_classes,
        }

    # 按类别分层
    class_to_keys = defaultdict(list)
    for key, info in pair_info.items():
        for cls_id in info["classes"]:
            class_to_keys[cls_id].append(key)

    # 为每个key分配split
    train_keys, val_keys, test_keys = set(), set(), set()

    # 确保每个类别都有足够的样本
    for cls_id, keys in class_to_keys.items():
        random.shuffle(keys)
        n = len(keys)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))

        # 已经分配到其他split的key优先保持
        remaining = [k for k in keys if k not in train_keys and k not in val_keys and k not in test_keys]
        already_train = [k for k in keys if k in train_keys]
        already_val = [k for k in keys if k in val_keys]
        already_test = [k for k in keys if k in test_keys]

        # 补充不足的
        need_train = max(0, n_train - len(already_train))
        need_val = max(0, n_val - len(already_val))

        for k in remaining[:need_train]:
            train_keys.add(k)
        remaining = [k for k in remaining if k not in train_keys]
        for k in remaining[:need_val]:
            val_keys.add(k)
        remaining = [k for k in remaining if k not in val_keys]
        for k in remaining:
            test_keys.add(k)

    # 组装
    splits = {"train": [], "val": [], "test": []}
    for key in train_keys:
        splits["train"].extend(pair_info[key]["items"])
    for key in val_keys:
        splits["val"].extend(pair_info[key]["items"])
    for key in test_keys:
        splits["test"].extend(pair_info[key]["items"])

    return splits


def copy_files(splits, output_dir):
    """复制文件到train/val/test目录"""
    for split_name, samples in splits.items():
        img_dir = output_dir / split_name / "images"
        lbl_dir = output_dir / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for s in samples:
            dst_img = img_dir / f"{s['stem']}.bmp"
            dst_lbl = lbl_dir / f"{s['stem']}.txt"
            if not dst_img.exists():
                shutil.copy2(s["image_path"], dst_img)
            if not dst_lbl.exists():
                shutil.copy2(s["label_path"], dst_lbl)

        print(f"  {split_name}: {len(samples)} 张图像")


def print_statistics(splits):
    """打印划分统计"""
    for split_name, samples in splits.items():
        class_count = defaultdict(int)
        for s in samples:
            for cls_id in s["classes"]:
                class_count[cls_id] += 1
        print(f"\n  [{split_name}] 共 {len(samples)} 张")
        for cls_id in sorted(class_count.keys()):
            print(f"    {CLASS_NAMES[cls_id]}: {class_count[cls_id]}")


def main():
    print("=" * 60)
    print("毫米波安检数据集准备")
    print("=" * 60)

    # 1. 收集样本
    print("\n[1/4] 收集标注样本...")
    old_samples = collect_labeled_samples(OLD_DATA, "旧数据集")
    new_samples = collect_labeled_samples(NEW_DATA, "新数据集")
    print(f"  旧数据集: {len(old_samples)} 张")
    print(f"  新数据集: {len(new_samples)} 张")

    all_samples = old_samples + new_samples
    print(f"  合计: {len(all_samples)} 张标注图像")

    # 2. 划分
    print("\n[2/4] 划分数据集 (训练:验证:测试 = 7:1.5:1.5)...")
    splits = split_dataset(all_samples, train_ratio=0.7, val_ratio=0.15)
    print_statistics(splits)

    # 3. 复制文件
    print(f"\n[3/4] 复制文件到 {OUTPUT}...")
    copy_files(splits, OUTPUT)

    # 4. 生成dataset.yaml
    print("\n[4/4] 生成配置文件...")
    yaml_path = BASE / "configs" / "dataset.yaml"
    yaml_content = f"""# 毫米波安检违禁品检测数据集
path: {OUTPUT.as_posix()}
train: train/images
val: val/images
test: test/images

nc: 4
names:
  0: lighter
  1: knife
  2: phone
  3: cigarette_case
"""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"  配置文件: {yaml_path}")

    print("\n" + "=" * 60)
    print("数据准备完成!")
    print(f"  训练集: {len(splits['train'])} 张")
    print(f"  验证集: {len(splits['val'])} 张")
    print(f"  测试集: {len(splits['test'])} 张")
    print("=" * 60)


if __name__ == "__main__":
    main()
