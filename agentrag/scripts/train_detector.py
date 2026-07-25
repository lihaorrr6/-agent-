"""
YOLOv8 水下生物检测训练脚本
- 使用 GPU 训练（自动检测）
- 100 轮训练 + 早停机制
- Mosaic 数据增强
- 自动保存最佳模型
- 训练完成后生成评估报告

用法:
    python scripts/train_detector.py [--epochs 100] [--model yolov8n.pt]
"""

from __future__ import annotations

import sys
import os
import json
import time
from pathlib import Path
from datetime import datetime

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODELS_DIR = ROOT / "models" / "detection"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def check_gpu():
    """检查 GPU 是否可用"""
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
        print(f"[GPU] {gpu_name} x {gpu_count}")
        return True
    else:
        print("[CPU] 未检测到 GPU，将使用 CPU 训练（速度较慢）")
        return False


def train(args: dict):
    """执行训练"""
    from ultralytics import YOLO
    
    data_yaml = ROOT / "data" / "detection" / "merged" / "dataset.yaml"
    if not data_yaml.exists():
        print(f"[ERROR] 数据集配置文件不存在: {data_yaml}")
        print("请先运行 scripts/merge_datasets.py 合并数据集")
        sys.exit(1)
    
    print("=" * 60)
    print("AquaBio 水下生物检测 YOLOv8 训练")
    print("=" * 60)
    print(f"数据集: {data_yaml}")
    print(f"基模型: {args['model']}")
    print(f"训练轮数: {args['epochs']}")
    print(f"图片尺寸: {args['imgsz']}")
    print(f"批次大小: {args['batch']}")
    print(f"设备: {args['device']}")
    print(f"早停耐心值: {args['patience']}")
    print("=" * 60)
    
    # 检查 GPU
    has_gpu = check_gpu()
    device = args["device"]
    
    # 加载模型
    print(f"\n[1/5] 加载基模型 {args['model']}...")
    model = YOLO(args["model"])
    
    # 训练
    print(f"\n[2/5] 开始训练...")
    start_time = time.time()
    
    # 数据增强参数
    augment_params = {
        "hsv_h": 0.015,       # HSV-Hue 增强
        "hsv_s": 0.7,         # HSV-Saturation 增强
        "hsv_v": 0.4,         # HSV-Value 增强
        "degrees": 10.0,      # 旋转角度
        "translate": 0.1,     # 平移
        "scale": 0.5,         # 缩放
        "shear": 2.0,         # 剪切
        "perspective": 0.0005, # 透视变换
        "flipud": 0.5,        # 上下翻转概率
        "fliplr": 0.5,        # 左右翻转概率
        "mosaic": 1.0,        # Mosaic 增强（4图拼接）
        "mixup": 0.1,         # MixUp 增强
        "copy_paste": 0.1,    # Copy-Paste 增强
        "erasing": 0.4,       # 随机擦除
    }
    
    results = model.train(
        data=str(data_yaml),
        epochs=args["epochs"],
        imgsz=args["imgsz"],
        batch=args["batch"],
        device=device,
        workers=args.get("workers", 4),
        patience=args["patience"],
        save=True,
        save_period=10,        # 每 10 轮保存一次
        project=str(MODELS_DIR),
        name="aquabio_detector",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",      # 自动选择优化器
        verbose=True,
        seed=42,
        deterministic=True,
        single_cls=False,
        rect=False,
        cos_lr=True,           # 余弦学习率衰减
        close_mosaic=10,       # 最后 10 轮关闭 mosaic
        resume=False,
        amp=True,              # 自动混合精度（GPU）
        fraction=1.0,
        profile=False,
        freeze=None,
        multi_scale=False,
        overlap_mask=True,
        mask_ratio=4,
        dropout=0.0,
        val=True,
        plots=True,            # 生成图表
        # 数据增强参数
        **augment_params,
    )
    
    elapsed = time.time() - start_time
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)
    
    print(f"\n[3/5] 训练完成! 耗时: {hours}h {minutes}m {seconds}s")
    
    # 验证最佳模型
    print(f"\n[4/5] 评估最佳模型...")
    best_model_path = MODELS_DIR / "aquabio_detector" / "weights" / "best.pt"
    if best_model_path.exists():
        best_model = YOLO(str(best_model_path))
        metrics = best_model.val(
            data=str(data_yaml),
            split="test",
            imgsz=args["imgsz"],
            batch=args["batch"],
            device=device,
        )
        
        # 提取关键指标
        eval_results = {
            "model": args["model"],
            "epochs": args["epochs"],
            "imgsz": args["imgsz"],
            "batch": args["batch"],
            "train_time_seconds": elapsed,
            "device": "GPU" if has_gpu else "CPU",
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "per_class_ap50": {},
        }
        
        # 每类 AP50
        if hasattr(metrics.box, 'ap50') and metrics.box.ap50 is not None:
            ap50_list = metrics.box.ap50.tolist()
            UNIFIED_CLASSES = [
                "holothurian", "echinus", "scallop", "starfish",
                "fish", "jellyfish", "shark", "stingray",
                "corals", "diver", "turtle", "cuttlefish",
            ]
            for i, ap in enumerate(ap50_list):
                if i < len(UNIFIED_CLASSES):
                    eval_results["per_class_ap50"][UNIFIED_CLASSES[i]] = float(ap)
        
        print(f"\n  测试集评估结果:")
        print(f"  mAP@0.5:      {eval_results['mAP50']:.4f}")
        print(f"  mAP@0.5:0.95: {eval_results['mAP50_95']:.4f}")
        print(f"  Precision:    {eval_results['precision']:.4f}")
        print(f"  Recall:       {eval_results['recall']:.4f}")
        print(f"\n  各类别 AP@0.5:")
        for cls_name, ap in sorted(eval_results["per_class_ap50"].items(), key=lambda x: -x[1]):
            print(f"    {cls_name:15s}: {ap:.4f}")
        
        # 保存评估结果
        eval_path = MODELS_DIR / "aquabio_detector" / "eval_results.json"
        eval_path.write_text(
            json.dumps(eval_results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n  评估结果已保存: {eval_path}")
    else:
        print(f"  [WARN] 最佳模型不存在: {best_model_path}")
    
    # 导出 ONNX 模型
    print(f"\n[5/5] 导出 ONNX 模型...")
    try:
        if best_model_path.exists():
            export_model = YOLO(str(best_model_path))
            export_model.export(format="onnx", imgsz=args["imgsz"], half=has_gpu)
            onnx_path = MODELS_DIR / "aquabio_detector" / "weights" / "best.onnx"
            if onnx_path.exists():
                print(f"  ONNX 模型: {onnx_path}")
    except Exception as e:
        print(f"  [WARN] ONNX 导出失败: {e}")
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"模型目录: {MODELS_DIR / 'aquabio_detector'}")
    print(f"最佳权重: {MODELS_DIR / 'aquabio_detector' / 'weights' / 'best.pt'}")
    print("=" * 60)
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="YOLOv8 水下生物检测训练")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数 (默认 100)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", 
                        help="基模型 (yolov8n.pt / yolov8s.pt / yolov8m.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="图片尺寸")
    parser.add_argument("--batch", type=int, default=16, help="批次大小 (GPU 16, CPU 8)")
    parser.add_argument("--patience", type=int, default=20, help="早停耐心值")
    parser.add_argument("--workers", type=int, default=4, help="数据加载线程数")
    
    args = parser.parse_args()
    args_dict = vars(args)
    
    # 自动检测 device
    import torch
    if torch.cuda.is_available():
        args_dict["device"] = 0
    else:
        args_dict["device"] = "cpu"
        if args_dict["batch"] > 8:
            print(f"[INFO] CPU 模式，batch 从 {args_dict['batch']} 降至 8")
            args_dict["batch"] = 8
    
    train(args_dict)


if __name__ == "__main__":
    main()
