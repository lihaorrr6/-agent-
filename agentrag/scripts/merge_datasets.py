"""
数据集合并脚本：DUO + Aquarium + RUOD → 统一 YOLO 格式
处理流程：
1. COCO → YOLO 格式转换
2. 类别 ID 重映射（统一到 12 类）
3. 丢弃不需要的类别（Aquarium 的 penguin/puffin/creatures）
4. 合并图片和标注到统一目录
5. 重新划分 train/val/test = 8:1:1
6. 生成 dataset.yaml 训练配置
"""

from __future__ import annotations

import json
import os
import sys
import shutil
import random
from pathlib import Path
from typing import Dict, List, Tuple

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "detection" / "merged"

# ============================================================
# 统一类别映射表（12 类）
# ============================================================
UNIFIED_CLASSES = [
    "holothurian",   # 0  海参
    "echinus",       # 1  海胆
    "scallop",       # 2  扇贝
    "starfish",      # 3  海星
    "fish",          # 4  鱼
    "jellyfish",     # 5  水母
    "shark",         # 6  鲨鱼
    "stingray",      # 7  魟鱼
    "corals",        # 8  珊瑚
    "diver",         # 9  潜水员
    "turtle",        # 10 海龟
    "cuttlefish",    # 11 墨鱼
]

# DUO 类别映射: DUO_id → unified_id
DUO_CATEGORY_MAP = {
    1: 0,   # holothurian
    2: 1,   # echinus
    3: 2,   # scallop
    4: 3,   # starfish
}

# Aquarium 类别映射: Aquarium_id → unified_id
# 丢弃: 0(creatures), 3(penguin), 4(puffin)
AQUARIUM_CATEGORY_MAP = {
    1: 4,   # fish
    2: 5,   # jellyfish
    5: 6,   # shark
    6: 3,   # starfish
    7: 7,   # stingray
}

# RUOD 类别映射: RUOD_id → unified_id
RUOD_CATEGORY_MAP = {
    1: 0,   # holothurian
    2: 1,   # echinus
    3: 2,   # scallop
    4: 3,   # starfish
    5: 4,   # fish
    6: 8,   # corals
    7: 9,   # diver
    8: 11,  # cuttlefish
    9: 10,  # turtle
    10: 5,  # jellyfish
}


def coco_to_yolo_bbox(coco_bbox: List[float], img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    """
    COCO bbox [x, y, w, h] (左上角坐标+宽高) → YOLO 格式 [x_center, y_center, w, h]（归一化）
    """
    x, y, w, h = coco_bbox
    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    w_norm = w / img_w
    h_norm = h / img_h
    return x_center, y_center, w_norm, h_norm


def process_coco_dataset(
    coco_json_path: Path,
    images_dir: Path,
    category_map: Dict[int, int],
    output_images_dir: Path,
    output_labels_dir: Path,
    prefix: str = "",
    max_images: int = None,
) -> int:
    """
    处理一个 COCO 格式数据集，转换为 YOLO 格式。
    
    Args:
        coco_json_path: COCO 标注文件路径
        images_dir: 图片目录
        category_map: 类别 ID 映射
        output_images_dir: 输出图片目录
        output_labels_dir: 输出标注目录
        prefix: 文件名前缀（避免冲突）
        max_images: 最大处理图片数（None=全部）
    
    Returns:
        成功处理的图片数
    """
    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)
    
    # 构建 image_id → image_info 映射
    images_map = {img["id"]: img for img in coco_data["images"]}
    
    # 构建 image_id → annotations 列表
    ann_map: Dict[int, List[dict]] = {}
    for ann in coco_data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in ann_map:
            ann_map[img_id] = []
        ann_map[img_id].append(ann)
    
    processed_count = 0
    skipped_categories = set()
    
    image_ids = list(images_map.keys())
    if max_images and max_images < len(image_ids):
        random.shuffle(image_ids)
        image_ids = image_ids[:max_images]
    
    for img_id in image_ids:
        img_info = images_map[img_id]
        img_filename = img_info["file_name"]
        img_w = img_info["width"]
        img_h = img_info["height"]
        
        # 查找图片文件
        img_path = images_dir / img_filename
        if not img_path.exists():
            # 尝试在子目录中查找
            found = False
            for sub_path in images_dir.rglob(img_filename):
                img_path = sub_path
                found = True
                break
            if not found:
                print(f"  ⚠ 图片不存在: {img_filename}")
                continue
        
        # 生成 YOLO 标注
        annotations = ann_map.get(img_id, [])
        yolo_lines = []
        has_valid_annotation = False
        
        for ann in annotations:
            coco_cat_id = ann["category_id"]
            if coco_cat_id not in category_map:
                skipped_categories.add(coco_cat_id)
                continue
            
            unified_id = category_map[coco_cat_id]
            bbox = ann["bbox"]
            x_c, y_c, w, h = coco_to_yolo_bbox(bbox, img_w, img_h)
            
            # 验证 bbox 合法性
            if w <= 0 or h <= 0 or x_c < 0 or x_c > 1 or y_c < 0 or y_c > 1:
                continue
            
            yolo_lines.append(f"{unified_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")
            has_valid_annotation = True
        
        if not has_valid_annotation and annotations:
            # 有标注但都被过滤了（类别不在映射中），跳过
            continue
        
        # 复制图片（用前缀避免冲突）
        new_img_name = f"{prefix}{img_filename}"
        shutil.copy2(img_path, output_images_dir / new_img_name)
        
        # 写入 YOLO 标注（即使没有 bbox，也写空文件表示负样本）
        label_name = Path(new_img_name).stem + ".txt"
        (output_labels_dir / label_name).write_text("\n".join(yolo_lines), encoding="utf-8")
        
        processed_count += 1
    
    if skipped_categories:
        print(f"  ℹ 跳过的类别 ID: {sorted(skipped_categories)}")
    
    return processed_count


def process_duo_dataset(output_dir: Path) -> int:
    """处理 DUO 数据集"""
    print("\n" + "=" * 60)
    print("处理 DUO 数据集...")
    print("=" * 60)
    
    duo_root = ROOT / "DUO" / "DUO"
    
    # 训练集
    train_json = duo_root / "annotations" / "instances_train.json"
    train_images = duo_root / "images"
    
    count = process_coco_dataset(
        coco_json_path=train_json,
        images_dir=train_images,
        category_map=DUO_CATEGORY_MAP,
        output_images_dir=output_dir / "images" / "all",
        output_labels_dir=output_dir / "labels" / "all",
        prefix="duo_",
    )
    
    # 测试集
    test_json = duo_root / "annotations" / "instances_test.json"
    test_images = duo_root / "images"
    
    count += process_coco_dataset(
        coco_json_path=test_json,
        images_dir=test_images,
        category_map=DUO_CATEGORY_MAP,
        output_images_dir=output_dir / "images" / "all",
        output_labels_dir=output_dir / "labels" / "all",
        prefix="duo_test_",
    )
    
    print(f"  ✅ DUO 处理完成: {count} 张图片")
    return count


def process_aquarium_dataset(output_dir: Path) -> int:
    """处理 Aquarium 数据集"""
    print("\n" + "=" * 60)
    print("处理 Aquarium 数据集...")
    print("=" * 60)
    
    aquarium_root = ROOT / "Aquarium"
    total = 0
    
    for split in ["train", "valid", "test"]:
        json_path = aquarium_root / split / "_annotations.coco.json"
        images_dir = aquarium_root / split
        
        if not json_path.exists():
            print(f"  ⚠ 跳过 {split}，标注文件不存在")
            continue
        
        count = process_coco_dataset(
            coco_json_path=json_path,
            images_dir=images_dir,
            category_map=AQUARIUM_CATEGORY_MAP,
            output_images_dir=output_dir / "images" / "all",
            output_labels_dir=output_dir / "labels" / "all",
            prefix=f"aq_{split}_",
        )
        total += count
    
    print(f"  ✅ Aquarium 处理完成: {total} 张图片")
    return total


def process_ruod_dataset(output_dir: Path) -> int:
    """处理 RUOD 数据集"""
    print("\n" + "=" * 60)
    print("处理 RUOD 数据集...")
    print("=" * 60)
    
    ruod_root = ROOT / "RUOD" / "RUOD"
    total = 0
    
    # 训练集
    train_json = ruod_root / "RUOD_ANN" / "instances_train.json"
    train_images = ruod_root / "RUOD_pic" / "train"
    
    if train_json.exists():
        count = process_coco_dataset(
            coco_json_path=train_json,
            images_dir=train_images,
            category_map=RUOD_CATEGORY_MAP,
            output_images_dir=output_dir / "images" / "all",
            output_labels_dir=output_dir / "labels" / "all",
            prefix="ruod_train_",
        )
        total += count
    else:
        print("  ⚠ RUOD 训练集标注不存在")
    
    # 测试集
    test_json = ruod_root / "RUOD_ANN" / "instances_test.json"
    test_images = ruod_root / "RUOD_pic" / "test"
    
    if test_json.exists():
        count = process_coco_dataset(
            coco_json_path=test_json,
            images_dir=test_images,
            category_map=RUOD_CATEGORY_MAP,
            output_images_dir=output_dir / "images" / "all",
            output_labels_dir=output_dir / "labels" / "all",
            prefix="ruod_test_",
        )
        total += count
    
    # RUOD 环境测试集（作为额外测试数据）
    env_ann_dir = ruod_root / "Environmet_ANN"
    env_pic_dir = ruod_root / "Environment_pic"
    
    for env_file in env_ann_dir.glob("instances_*.json"):
        env_name = env_file.stem.replace("instances_", "")
        env_img_dir = env_pic_dir / env_name
        if env_img_dir.exists():
            count = process_coco_dataset(
                coco_json_path=env_file,
                images_dir=env_img_dir,
                category_map=RUOD_CATEGORY_MAP,
                output_images_dir=output_dir / "images" / "all",
                output_labels_dir=output_dir / "labels" / "all",
                prefix=f"ruod_env_{env_name}_",
            )
            total += count
    
    print(f"  ✅ RUOD 处理完成: {total} 张图片")
    return total


def split_dataset(output_dir: Path, train_ratio: float = 0.8, val_ratio: float = 0.1, seed: int = 42):
    """划分数据集为 train/val/test"""
    print("\n" + "=" * 60)
    print("划分数据集 train/val/test...")
    print("=" * 60)
    
    all_images_dir = output_dir / "images" / "all"
    all_labels_dir = output_dir / "labels" / "all"
    
    # 获取所有有标注的图片
    image_files = []
    for label_file in sorted(all_labels_dir.glob("*.txt")):
        img_name = label_file.stem
        # 查找对应图片（可能是 .jpg 或 .JPG）
        for ext in [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]:
            img_path = all_images_dir / (img_name + ext)
            if img_path.exists():
                image_files.append((img_path, label_file))
                break
    
    print(f"  总有效图片: {len(image_files)} 张")
    
    # 统计每个类别的 bbox 数量
    class_counts = {i: 0 for i in range(len(UNIFIED_CLASSES))}
    for _, label_file in image_files:
        for line in label_file.read_text().strip().split("\n"):
            if line.strip():
                cls_id = int(line.split()[0])
                if cls_id in class_counts:
                    class_counts[cls_id] += 1
    
    print("  各类别 bbox 数量:")
    for cls_id, count in sorted(class_counts.items()):
        print(f"    {cls_id:2d} {UNIFIED_CLASSES[cls_id]:15s}: {count:6d}")
    
    # 打乱并划分
    random.seed(seed)
    random.shuffle(image_files)
    
    n_total = len(image_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_files = image_files[:n_train]
    val_files = image_files[n_train:n_train + n_val]
    test_files = image_files[n_train + n_val:]
    
    # 复制到对应目录
    for split_name, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        
        for img_path, lbl_path in files:
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(lbl_path, lbl_out / lbl_path.name)
        
        print(f"  {split_name}: {len(files)} 张")
    
    # 清理 all 目录
    print("  清理临时文件...")
    shutil.rmtree(all_images_dir, ignore_errors=True)
    shutil.rmtree(all_labels_dir, ignore_errors=True)


def generate_yaml(output_dir: Path):
    """生成 YOLO 训练配置文件"""
    yaml_path = output_dir / "dataset.yaml"
    
    # 使用相对路径（相对于 yaml 文件位置）
    yaml_content = f"""# AquaBio 水下生物检测数据集
# 来源: DUO + Aquarium + RUOD 合并
# 类别数: {len(UNIFIED_CLASSES)}
# 生成时间: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}

path: {output_dir.as_posix()}
train: images/train
val: images/val
test: images/test

nc: {len(UNIFIED_CLASSES)}
names: {UNIFIED_CLASSES}
"""
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"\n  ✅ 配置文件已生成: {yaml_path}")


def main():
    """主函数"""
    print("=" * 60)
    print("AquaBio 水下生物检测数据集合并工具")
    print("=" * 60)
    print(f"统一类别 ({len(UNIFIED_CLASSES)} 类): {UNIFIED_CLASSES}")
    
    # 创建输出目录
    output_dir = DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建临时 all 目录
    (output_dir / "images" / "all").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "all").mkdir(parents=True, exist_ok=True)
    
    # 处理三个数据集
    total_duo = process_duo_dataset(output_dir)
    total_aquarium = process_aquarium_dataset(output_dir)
    total_ruod = process_ruod_dataset(output_dir)
    
    print("\n" + "=" * 60)
    print("合并统计")
    print("=" * 60)
    print(f"  DUO:      {total_duo:6d} 张")
    print(f"  Aquarium: {total_aquarium:6d} 张")
    print(f"  RUOD:     {total_ruod:6d} 张")
    print(f"  ─────────────────")
    print(f"  合计:     {total_duo + total_aquarium + total_ruod:6d} 张")
    
    # 划分数据集
    split_dataset(output_dir)
    
    # 生成配置
    generate_yaml(output_dir)
    
    print("\n" + "=" * 60)
    print("✅ 数据集合并完成！")
    print(f"   输出目录: {output_dir}")
    print(f"   配置文件: {output_dir / 'dataset.yaml'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
