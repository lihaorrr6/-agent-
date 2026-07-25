"""
水下目标检测推理模块
使用训练好的 YOLOv8 模型进行推理
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


class UnderwaterDetector:
    """水下生物目标检测器"""
    
    CLASS_NAMES = [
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
    
    CLASS_NAMES_CN = {
        "holothurian": "海参",
        "echinus": "海胆",
        "scallop": "扇贝",
        "starfish": "海星",
        "fish": "鱼",
        "jellyfish": "水母",
        "shark": "鲨鱼",
        "stingray": "魟鱼",
        "corals": "珊瑚",
        "diver": "潜水员",
        "turtle": "海龟",
        "cuttlefish": "墨鱼",
    }
    
    def __init__(self, model_path: Optional[str] = None):
        """
        初始化检测器
        
        Args:
            model_path: 模型路径，默认使用训练好的 best.pt
        """
        if model_path is None:
            model_path = ROOT / "models" / "detection" / "aquabio_detector" / "weights" / "best.pt"
        
        self.model_path = Path(model_path)
        self._model = None
    
    @property
    def model(self):
        """延迟加载模型"""
        if self._model is None:
            from ultralytics import YOLO
            if not self.model_path.exists():
                raise FileNotFoundError(f"模型文件不存在: {self.model_path}\n请先运行训练脚本")
            self._model = YOLO(str(self.model_path))
        return self._model
    
    def detect(self, image, conf_threshold: float = 0.25, iou_threshold: float = 0.45) -> dict:
        """
        检测图片中的水下生物
        
        Args:
            image: PIL Image 或 numpy array 或 图片路径
            conf_threshold: 置信度阈值
            iou_threshold: NMS IoU 阈值
            
        Returns:
            {
                "detections": [
                    {
                        "class_name": "starfish",
                        "class_name_cn": "海星",
                        "confidence": 0.95,
                        "bbox": [x1, y1, x2, y2],
                        "bbox_norm": [x_center, y_center, w, h],
                    },
                    ...
                ],
                "count_by_class": {"starfish": 3, "fish": 1, ...},
                "total_count": 5,
                "image_size": [w, h],
            }
        """
        results = self.model.predict(
            source=image,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False,
        )
        
        result = results[0]
        detections = []
        count_by_class = {}
        
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()      # [x1, y1, x2, y2]
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            # 获取归一化 bbox
            if result.boxes.xywhn is not None:
                boxes_norm = result.boxes.xywhn.cpu().numpy()
            else:
                boxes_norm = []
            
            for i in range(len(boxes)):
                cls_id = cls_ids[i]
                if cls_id >= len(self.CLASS_NAMES):
                    continue
                
                class_name = self.CLASS_NAMES[cls_id]
                class_name_cn = self.CLASS_NAMES_CN.get(class_name, class_name)
                confidence = float(confs[i])
                bbox = boxes[i].tolist()
                
                det = {
                    "class_name": class_name,
                    "class_name_cn": class_name_cn,
                    "class_id": int(cls_id),
                    "confidence": round(confidence, 4),
                    "bbox": [round(x, 1) for x in bbox],
                }
                
                if len(boxes_norm) > i:
                    det["bbox_norm"] = [round(x, 4) for x in boxes_norm[i].tolist()]
                
                detections.append(det)
                
                # 统计
                key = f"{class_name_cn}({class_name})"
                count_by_class[key] = count_by_class.get(key, 0) + 1
        
        orig_shape = result.orig_shape if hasattr(result, 'orig_shape') else [640, 640]
        
        return {
            "detections": sorted(detections, key=lambda x: -x["confidence"]),
            "count_by_class": count_by_class,
            "total_count": len(detections),
            "image_size": [orig_shape[1], orig_shape[0]],
        }
    
    def detect_with_visualization(self, image, conf_threshold: float = 0.25) -> tuple[dict, np.ndarray]:
        """
        检测并返回带标注框的图片
        
        Returns:
            (detection_result, annotated_image_numpy)
        """
        results = self.model.predict(
            source=image,
            conf=conf_threshold,
            verbose=False,
        )
        
        result = results[0]
        detection = self.detect(image, conf_threshold)
        
        # 获取带标注的图片
        annotated = result.plot()
        
        return detection, annotated


# 全局单例
_detector: Optional[UnderwaterDetector] = None


def get_detector() -> UnderwaterDetector:
    """获取全局检测器实例"""
    global _detector
    if _detector is None:
        _detector = UnderwaterDetector()
    return _detector
