"""
Agent 驱动的水下目标增强检测 —— ReAct 循环
============================================

与现有 RAG Q&A Agent（只查资料）不同，本模块让 Agent 直接编排检测流水线：
  VLM 视觉理解 → 退化评估 → 选择策略 → 增强 → 检测 → 小目标重检 → RAG验证 → 报告

ReAct = Thought → Action → Observation 循环
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))  # 确保 src/ 在 path 中，aquabio_mrag 等包才能正确 import

# 将 Ultralytics/matplotlib 配置目录重定向到项目内，避免写 AppData
_local_config = ROOT / ".config"
_local_config.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_local_config / "ultralytics"))
os.environ.setdefault("ULTRALYTICS_CONFIG_DIR", str(_local_config / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(_local_config / "matplotlib"))


# ============================================================
# 工具 1：退化评估
# ============================================================

def assess_degradation(image: np.ndarray) -> dict:
    """评估水下图像退化程度，返回 0~1 评分和推荐策略"""
    import cv2

    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    sat_mean = float(np.mean(hsv[:, :, 1]))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    contrast_std = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 蓝绿色调占比
    blue_green = np.mean((hsv[:, :, 0] > 80) & (hsv[:, :, 0] < 150))

    color_cast = 0.1
    color_issue = "色彩正常"
    if sat_mean < 30:
        color_cast = 0.7
        color_issue = "严重低饱和度"
    elif blue_green > 0.7:
        color_cast = 0.5
        color_issue = "典型水下蓝绿色偏"

    contrast = 0.1
    contrast_issue = "对比度正常"
    if contrast_std < 25:
        contrast = 0.8
        contrast_issue = "严重低对比度"
    elif contrast_std < 40:
        contrast = 0.4
        contrast_issue = "中度低对比度"

    blur = 0.1
    blur_issue = "清晰度正常"
    if lap_var < 50:
        blur = min(1.0, (50 - lap_var) / 50)
        blur_issue = "严重模糊"
    elif lap_var < 150:
        blur = 0.4
        blur_issue = "中度模糊"

    overall = max(color_cast, contrast, blur)
    if overall >= 0.5:
        recommendation = "membrane_net"
        reason = f"综合退化 {overall:.2f}，建议 MembraneNet 深度增强"
    else:
        recommendation = "none"
        reason = f"综合退化 {overall:.2f}，图像质量尚可"

    return {
        "color_cast": round(color_cast, 2),
        "color_issue": color_issue,
        "contrast": round(contrast, 2),
        "contrast_issue": contrast_issue,
        "blur": round(blur, 2),
        "blur_issue": blur_issue,
        "overall": round(overall, 2),
        "recommendation": recommendation,
        "reason": reason,
        "sat_mean": round(sat_mean, 1),
        "contrast_std": round(contrast_std, 1),
        "lap_var": round(lap_var, 1),
    }


# ============================================================
# 工具 2：图像增强
# ============================================================

_enhancer = None
_detector = None


def _get_enhancer():
    global _enhancer
    if _enhancer is None:
        from src.aquabio_detection.enhancer import UnderwaterEnhancer
        _enhancer = UnderwaterEnhancer()
    return _enhancer


def _get_detector():
    global _detector
    if _detector is None:
        from src.aquabio_detection import UnderwaterDetector
        _detector = UnderwaterDetector()
    return _detector


def tool_enhance(image: np.ndarray) -> dict:
    """
    调用 MembraneNet 增强水下图像。

    MembraneNet 的 Swin Transformer 窗口大小固定为 8，
    要求输入尺寸能被 8 整除。训练分辨率为 256x256。
    因此先 resize 到 256x256 推理，再缩放回原尺寸。
    """
    import cv2
    t0 = time.time()
    h, w = image.shape[:2]

    try:
        enhancer = _get_enhancer()
        enhancer._ensure_loaded()  # 确保模型已加载
        # resize 到 256x256 推理（Swin Transformer 窗口要求）
        img_256 = cv2.resize(image, (256, 256), interpolation=cv2.INTER_LANCZOS4)
        enhanced_256 = enhancer._model.enhance_single(img_256)
        # 缩放回原尺寸
        if h != 256 or w != 256:
            enhanced = cv2.resize(enhanced_256, (w, h), interpolation=cv2.INTER_LANCZOS4)
        else:
            enhanced = enhanced_256
        ms = (time.time() - t0) * 1000
        return {
            "success": True,
            "image": enhanced,
            "time_ms": round(ms, 1),
            "method": "MembraneNet (256x256)",
        }
    except Exception as e:
        return {
            "success": False,
            "image": image,
            "time_ms": 0,
            "error": str(e),
        }


# ============================================================
# 工具 3：目标检测
# ============================================================

def tool_detect(image: np.ndarray, conf: float = 0.25) -> dict:
    """调用 YOLOv8n 检测水下生物"""
    t0 = time.time()
    try:
        detector = _get_detector()
        result = detector.detect(image, conf_threshold=conf)
        ms = (time.time() - t0) * 1000
        return {
            "success": True,
            "detections": result.get("detections", []),
            "total_count": result.get("total_count", 0),
            "count_by_class": result.get("count_by_class", {}),
            "time_ms": round(ms, 1),
        }
    except Exception as e:
        return {
            "success": False,
            "detections": [],
            "total_count": 0,
            "time_ms": 0,
            "error": str(e),
        }


# ============================================================
# 工具 4：RAG 知识检索
# ============================================================

def tool_rag_search(query: str, top_k: int = 3) -> dict:
    """
    从知识库检索物种信息，用于验证检测结果。
    优先使用 ChromaDB 向量检索，失败时回退到 JSONL 关键词搜索。
    """
    t0 = time.time()

    # 先尝试 ChromaDB 向量检索
    try:
        from aquabio_mrag.retrieval import MultiSourceRetriever
        from aquabio_mrag.config import MRAGPaths, MRAGSettings

        paths = MRAGPaths(ROOT / "data" / "mrag")
        paths.vector_db = ROOT / "data" / "mrag" / "vector_db" / "chroma"
        settings = MRAGSettings()
        retriever = MultiSourceRetriever(paths, settings)
        results = retriever.text_search(query, top_k=top_k)

        if results and len(results) > 0:
            ms = (time.time() - t0) * 1000
            return {
                "success": True,
                "results": results,
                "count": len(results),
                "time_ms": round(ms, 1),
                "method": "chromadb",
            }
    except Exception as e:
        print(f"  [RAG] ChromaDB 不可用 ({e})，回退到关键词搜索")

    # 回退：直接读 JSONL 文件做关键词搜索
    try:
        import json as _json

        knowledge_path = ROOT / "data" / "mrag" / "knowledge" / "rag_documents_combined.jsonl"
        if not knowledge_path.exists():
            return {
                "success": False,
                "results": [],
                "count": 0,
                "time_ms": 0,
                "error": f"知识库文件不存在: {knowledge_path}",
            }

        # 加载所有文档
        docs = []
        with open(knowledge_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    docs.append(_json.loads(line))

        # 关键词匹配打分
        query_lower = query.lower()
        query_terms = [t for t in query_lower.split() if len(t) > 1]

        scored = []
        for doc in docs:
            content = doc.get("content", "")
            content_lower = content.lower()
            metadata = doc.get("metadata", {})
            title = metadata.get("title", "") if isinstance(metadata, dict) else ""
            title_lower = title.lower() if title else ""

            # 计算匹配分数
            score = 0.0
            for term in query_terms:
                if term in title_lower:
                    score += 3.0  # 标题匹配权重高
                if term in content_lower:
                    score += 1.0  # 内容匹配
                    # 匹配次数
                    score += min(content_lower.count(term) * 0.2, 2.0)

            if score > 0:
                scored.append({
                    "content": content,
                    "metadata": metadata,
                    "final_score": round(score, 2),
                    "title": title,
                })

        # 按分数排序取 top_k
        scored.sort(key=lambda x: -x["final_score"])
        results = scored[:top_k]

        ms = (time.time() - t0) * 1000
        return {
            "success": True,
            "results": results,
            "count": len(results),
            "time_ms": round(ms, 1),
            "method": "keyword_fallback",
        }
    except Exception as e:
        return {
            "success": False,
            "results": [],
            "count": 0,
            "time_ms": 0,
            "error": str(e),
        }


# ============================================================
# 工具 5：VLM 视觉理解 (Gemini 2.5 Flash)
# ============================================================

_vlm_client = None


def _get_vlm():
    """懒加载 VLM 配置，支持 Gemini 和 DeepSeek"""
    global _vlm_client
    if _vlm_client is None:
        try:
            from src.aquabio.config import load_env
            load_env(ROOT / ".env")

            # 优先 Qwen VL（支持图片），其次 DeepSeek，最后 Gemini
            qw_key = os.getenv("QWEN_API_KEY", "")
            ds_key = os.getenv("DEEPSEEK_API_KEY", "")
            gm_key = os.getenv("GEMINI_API_KEY", "")

            if qw_key and "replace_with" not in qw_key:
                _vlm_client = {
                    "provider": "qwen",
                    "api_key": qw_key,
                    "model": os.getenv("QWEN_VL_MODEL", "qwen-vl-plus"),
                    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                }
            elif ds_key and "replace_with" not in ds_key:
                _vlm_client = {
                    "provider": "deepseek",
                    "api_key": ds_key,
                    "model": os.getenv("DEEPSEEK_VLM_MODEL", "deepseek-chat"),
                    "base_url": "https://api.deepseek.com/v1/chat/completions",
                }
            elif gm_key and "replace_with" not in gm_key:
                _vlm_client = {
                    "provider": "gemini",
                    "api_key": gm_key,
                    "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                    "base_url": "https://generativelanguage.googleapis.com/v1beta",
                }
            else:
                _vlm_client = None
        except Exception:
            _vlm_client = None
    return _vlm_client


def tool_vlm_describe(image: np.ndarray) -> dict:
    """
    调用 VLM (DeepSeek 或 Gemini) 分析水下图像内容。
    返回场景描述、可能物种、退化特征等信息。
    如果 API 不可用则返回降级结果。
    """
    import tempfile, base64
    import requests as req

    t0 = time.time()
    vlm = _get_vlm()

    if vlm is None:
        return {
            "success": False,
            "description": "(VLM 不可用，未配置 DEEPSEEK_API_KEY 或 GEMINI_API_KEY)",
            "possible_species": [],
            "degradation_hints": [],
            "time_ms": 0,
            "skipped": True,
        }

    try:
        # 保存临时图片并 base64 编码
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            Image.fromarray(image).save(f, format="JPEG", quality=85)
            tmp_path = f.name

        with open(tmp_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("ascii")
        os.unlink(tmp_path)

        prompt_text = (
            "请分析这张水下图像，返回JSON格式：\n"
            '{"description": "场景描述", "possible_species": ["可能的中文物种名"], '
            '"degradation": ["退化特征如色偏/模糊等"], "confidence": 0.8}\n'
            "重点关注：1)可见海洋生物 2)图像质量退化"
        )

        if vlm["provider"] == "qwen":
            # Qwen VL: OpenAI 兼容格式，支持 image_url
            payload = {
                "model": vlm["model"],
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {
                            "url": f"data:image/jpeg;base64,{img_b64}"
                        }},
                    ],
                }],
                "temperature": 0.1,
                "max_tokens": 500,
            }
            resp = req.post(
                vlm["base_url"],
                json=payload,
                headers={
                    "Authorization": f"Bearer {vlm['api_key']}",
                    "Content-Type": "application/json",
                },
                timeout=30,
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"]
            else:
                return {"success": False, "description": f"Qwen VL API {resp.status_code}: {resp.text[:200]}",
                        "possible_species": [], "degradation_hints": [], "time_ms": 0}

        elif vlm["provider"] == "deepseek":
            # DeepSeek: OpenAI 兼容格式
            # 注意：deepseek-chat 不支持图片，用纯文本描述退化评估结果让 LLM 推理
            prompt_text_vlm = (
                f"我正在分析一张水下图像。计算机视觉工具评估结果："
                f"色偏评分={degradation.get('color_cast', '?')}，"
                f"对比度评分={degradation.get('contrast', '?')}，"
                f"模糊度评分={degradation.get('blur', '?')}。"
                f"图像尺寸={image.shape[1]}x{image.shape[0]}。"
                f"请根据这些信息推测：1)这张水下照片可能拍到了什么海洋生物？"
                f"2)图像质量如何？返回JSON格式。"
            )
            payload = {
                "model": vlm["model"],
                "messages": [{
                    "role": "user",
                    "content": prompt_text_vlm,
                }],
                "temperature": 0.1,
                "max_tokens": 500,
                "response_format": {"type": "json_object"},
            }
            resp = req.post(
                vlm["base_url"],
                json=payload,
                headers={
                    "Authorization": f"Bearer {vlm['api_key']}",
                    "Content-Type": "application/json",
                },
                timeout=30,
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"]
            else:
                return {"success": False, "description": f"DeepSeek API {resp.status_code}: {resp.text[:200]}",
                        "possible_species": [], "degradation_hints": [], "time_ms": 0}

        else:  # Gemini
            payload = {
                "contents": [{
                    "role": "user",
                    "parts": [
                        {"text": prompt_text},
                        {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                    ],
                }],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            }
            url = f"{vlm['base_url']}/models/{vlm['model']}:generateContent"
            resp = req.post(url, json=payload, headers={"x-goog-api-key": vlm["api_key"]}, timeout=30)
            if resp.status_code == 200:
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            else:
                return {"success": False, "description": f"Gemini API {resp.status_code}",
                        "possible_species": [], "degradation_hints": [], "time_ms": 0}

        # 解析 JSON 响应
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            # 尝试从文本中提取 JSON
            import re
            m = re.search(r'\{.*\}', text, re.DOTALL)
            if m:
                parsed = json.loads(m.group())
            else:
                parsed = {"description": text[:300]}

        ms = (time.time() - t0) * 1000
        return {
            "success": True,
            "description": parsed.get("description", "")[:300],
            "possible_species": parsed.get("possible_species", []),
            "degradation_hints": parsed.get("degradation", parsed.get("degradation_hints", [])),
            "confidence": parsed.get("confidence", 0),
            "provider": vlm["provider"],
            "model": vlm["model"],
            "time_ms": round(ms, 1),
        }

    except Exception as e:
        return {
            "success": False,
            "description": f"VLM 调用失败: {e}",
            "possible_species": [],
            "degradation_hints": [],
            "time_ms": 0,
        }


# ============================================================
# 工具 6：小目标二次检测
# ============================================================

def tool_redetect_small(image: np.ndarray, detections: list[dict],
                        min_box_area: int = 5000, conf_boost: float = 0.0) -> dict:
    """
    对小目标或低置信度区域进行裁剪放大后二次检测。

    策略：找到面积小于 min_box_area 的检测框，裁剪该区域（带 padding），
    放大到 640x640 后重新检测，合并结果。
    """
    import cv2
    t0 = time.time()
    h, w = image.shape[:2]
    merged = list(detections)  # 复制原始检测结果
    new_count = 0

    # 找出需要二次检测的小目标
    small_targets = []
    for d in detections:
        bbox = d.get("bbox", [0, 0, 0, 0])
        box_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        conf = d.get("confidence", 0)
        # 面积小 或 置信度中低 的目标
        if box_area < min_box_area or (conf < 0.5 and box_area < min_box_area * 3):
            small_targets.append(d)

    if not small_targets:
        return {
            "success": True,
            "detections": merged,
            "new_count": 0,
            "rechecked": 0,
            "time_ms": 0,
        }

    try:
        detector = _get_detector()

        for target in small_targets[:3]:  # 最多重检 3 个区域
            bbox = target.get("bbox", [0, 0, 0, 0])
            x1, y1, x2, y2 = [int(v) for v in bbox]

            # 加 30% padding
            bw = x2 - x1
            bh = y2 - y1
            pad_x = int(bw * 0.3)
            pad_y = int(bh * 0.3)
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)

            if cx2 - cx1 < 20 or cy2 - cy1 < 20:
                continue  # 太小，跳过

            # 裁剪区域
            crop = image[cy1:cy2, cx1:cx2]
            # 放大到 640x640
            crop_resized = cv2.resize(crop, (640, 640), interpolation=cv2.INTER_LANCZOS4)

            # 二次检测（降低阈值以发现更多目标）
            result = detector.detect(crop_resized, conf_threshold=0.15)

            # 将裁剪区域的坐标映射回原图
            scale_x = (cx2 - cx1) / 640.0
            scale_y = (cy2 - cy1) / 640.0

            for d in result.get("detections", []):
                orig_bbox = d["bbox"]
                # 映射回原图坐标
                mapped_x1 = cx1 + orig_bbox[0] * scale_x
                mapped_y1 = cy1 + orig_bbox[1] * scale_y
                mapped_x2 = cx1 + orig_bbox[2] * scale_x
                mapped_y2 = cy1 + orig_bbox[3] * scale_y

                d["bbox"] = [round(mapped_x1, 1), round(mapped_y1, 1),
                             round(mapped_x2, 1), round(mapped_y2, 1)]
                d["rechecked"] = True  # 标记为二次检测

                # 检查是否与已有检测重叠过多（简单 IoU 判断）
                is_duplicate = False
                for existing in merged:
                    eb = existing["bbox"]
                    iou = _calc_iou(d["bbox"], eb)
                    if iou > 0.5 and d["class_name"] == existing.get("class_name"):
                        # 取置信度更高的
                        if d["confidence"] > existing.get("confidence", 0):
                            existing["confidence"] = d["confidence"]
                        is_duplicate = True
                        break

                if not is_duplicate:
                    merged.append(d)
                    new_count += 1

        ms = (time.time() - t0) * 1000
        # 按置信度重新排序
        merged.sort(key=lambda x: -x.get("confidence", 0))

        return {
            "success": True,
            "detections": merged,
            "new_count": new_count,
            "rechecked": len(small_targets),
            "time_ms": round(ms, 1),
        }
    except Exception as e:
        return {
            "success": False,
            "detections": merged,
            "new_count": 0,
            "rechecked": len(small_targets),
            "time_ms": 0,
            "error": str(e),
        }


def _calc_iou(box1: list, box2: list) -> float:
    """计算两个 bbox 的 IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


# ============================================================
# Agent 核心：ReAct 循环
# ============================================================

class ReActAgent:
    """
    ReAct (Reasoning + Acting) Agent

    循环流程:
      Thought  → 分析当前状态，决定下一步
      Action   → 调用工具 (enhance / detect / rag_search)
      Observation → 观察工具返回结果
      重复直到完成或达到最大步数
    """

    def __init__(self, max_steps: int = 8, verbose: bool = True):
        self.max_steps = max_steps
        self.verbose = verbose
        self.trace: list[dict] = []  # 记录每一步的 Thought/Action/Observation

    def _log(self, step: int, phase: str, msg: str):
        if self.verbose:
            print(f"  [Step {step}] {phase}: {msg}")

    def run(self, image: np.ndarray, conf_threshold: float = 0.25) -> dict:
        """
        执行完整的 ReAct 循环

        流程: VLM理解 → 退化评估 → 增强 → 检测 → 小目标重检 → 重试 → RAG验证 → 报告

        Returns:
            {
                "vlm_result": dict,
                "degradation": dict,
                "enhanced": bool,
                "enhance_result": dict,
                "detect_result": dict,
                "verifications": list,
                "trace": list,
                "report": str,
                "timings": dict,
            }
        """
        timings = {}
        current_image = image.copy()
        enhanced = False
        enhance_result = {}
        detect_result = {}
        verifications = []
        degradation = {}
        vlm_result = {}

        # ============================================
        # Step 1: [感知] 退化评估
        # ============================================
        print("\n" + "=" * 60)
        print("Step 1: 退化评估")
        print("=" * 60)

        t0 = time.time()
        degradation = assess_degradation(image)
        timings["assess"] = (time.time() - t0) * 1000

        print(f"  色偏: {degradation['color_cast']} ({degradation['color_issue']})")
        print(f"  对比度: {degradation['contrast']} ({degradation['contrast_issue']})")
        print(f"  模糊度: {degradation['blur']} ({degradation['blur_issue']})")
        print(f"  综合: {degradation['overall']} → {degradation['reason']}")

        self.trace.append({
            "step": 1,
            "thought": f"图像退化评分 {degradation['overall']}，推荐策略: {degradation['recommendation']}",
            "action": "assess_degradation",
            "observation": degradation,
        })

        # ============================================
        # Step 2: [感知] VLM 视觉理解 (Gemini 2.5 Flash)
        # ============================================
        step = 2
        print(f"\n{'='*60}")
        print(f"Step {step}: VLM 视觉理解 (Gemini)")
        print("=" * 60)

        thought = "调用 VLM 分析图像内容，获取场景描述和可能物种"
        self._log(step, "Thought", thought)

        vlm_result = tool_vlm_describe(current_image)
        self._log(step, "Action", "tool_vlm_describe()")

        if vlm_result.get("success"):
            timings["vlm"] = vlm_result["time_ms"]
            desc = vlm_result.get("description", "")
            species_hints = vlm_result.get("possible_species", [])
            degr_hints = vlm_result.get("degradation_hints", [])
            self._log(step, "Observation", f"描述: {desc[:80]}...")
            if species_hints:
                self._log(step, "  可能物种", f"{species_hints}")
            if degr_hints:
                self._log(step, "  退化提示", f"{degr_hints}")
        elif vlm_result.get("skipped"):
            timings["vlm"] = 0
            self._log(step, "Observation", "VLM 未配置，跳过")
        else:
            timings["vlm"] = 0
            self._log(step, "Observation", f"VLM 调用失败: {vlm_result.get('description', '?')[:80]}")

        self.trace.append({
            "step": step,
            "thought": thought,
            "action": "tool_vlm_describe",
            "observation": {"success": vlm_result.get("success", False),
                           "description": vlm_result.get("description", "")[:100],
                           "possible_species": vlm_result.get("possible_species", [])},
        })
        step += 1

        # ============================================
        # Step 3: [决策+行动] 是否增强
        # ============================================
        if degradation["recommendation"] == "membrane_net":
            print(f"\n{'='*60}")
            print(f"Step {step}: 图像增强 (MembraneNet)")
            print("=" * 60)

            thought = f"退化评分 {degradation['overall']} >= 0.5，需要 MembraneNet 增强"
            self._log(step, "Thought", thought)

            enhance_result = tool_enhance(current_image)
            self._log(step, "Action", f"tool_enhance()")

            if enhance_result["success"]:
                current_image = enhance_result["image"]
                enhanced = True
                timings["enhance"] = enhance_result["time_ms"]
                self._log(step, "Observation", f"增强成功，耗时 {enhance_result['time_ms']:.0f}ms")
            else:
                timings["enhance"] = 0
                self._log(step, "Observation", f"增强失败: {enhance_result.get('error', '?')}，使用原图")

            self.trace.append({
                "step": step,
                "thought": thought,
                "action": "tool_enhance",
                "observation": {"success": enhance_result["success"], "time_ms": enhance_result.get("time_ms", 0)},
            })
            step += 1

        # ============================================
        # Step 3: [行动] 目标检测
        # ============================================
        print(f"\n{'='*60}")
        print(f"Step {step}: 目标检测 (YOLOv8n, conf={conf_threshold})")
        print("=" * 60)

        thought = "对当前图像运行 YOLOv8n 检测"
        self._log(step, "Thought", thought)

        detect_result = tool_detect(current_image, conf=conf_threshold)
        self._log(step, "Action", f"tool_detect(conf={conf_threshold})")

        total = detect_result.get("total_count", 0)
        timings["detect"] = detect_result.get("time_ms", 0)
        self._log(step, "Observation", f"检出 {total} 个目标")

        if total > 0:
            for d in detect_result.get("detections", [])[:5]:
                emoji = "🟢" if d["confidence"] >= 0.7 else ("🟡" if d["confidence"] >= 0.4 else "🔴")
                print(f"    {emoji} {d['class_name_cn']} ({d['class_name']}) conf={d['confidence']:.2%}")

        self.trace.append({
            "step": step,
            "thought": thought,
            "action": "tool_detect",
            "observation": {"total_count": total, "classes": list(detect_result.get("count_by_class", {}).keys())},
        })
        step += 1

        # ============================================
        # Step 4.5: [行动] 小目标二次检测
        # ============================================
        if total > 0 and step <= self.max_steps:
            print(f"\n{'='*60}")
            print(f"Step {step}: 小目标二次检测 (裁剪放大重检)")
            print("=" * 60)

            thought = f"对 {total} 个目标中的小目标/低置信度目标进行裁剪放大二次检测"
            self._log(step, "Thought", thought)

            redetect = tool_redetect_small(current_image, detect_result.get("detections", []))
            self._log(step, "Action", f"tool_redetect_small()")

            if redetect["success"]:
                new_count = redetect["new_count"]
                rechecked = redetect["rechecked"]
                timings["redetect"] = redetect["time_ms"]
                if new_count > 0:
                    self._log(step, "Observation", f"重检 {rechecked} 个区域，新增 {new_count} 个目标！")
                    detect_result["detections"] = redetect["detections"]
                    detect_result["total_count"] = len(redetect["detections"])
                    total = detect_result["total_count"]
                    # 更新统计
                    count_by_class = {}
                    for d in detect_result["detections"]:
                        key = f"{d['class_name_cn']}({d['class_name']})"
                        count_by_class[key] = count_by_class.get(key, 0) + 1
                    detect_result["count_by_class"] = count_by_class
                    # 显示新增目标
                    for d in detect_result["detections"]:
                        if d.get("rechecked"):
                            emoji = "🟢" if d["confidence"] >= 0.7 else ("🟡" if d["confidence"] >= 0.4 else "🔴")
                            print(f"    {emoji} [二次检测] {d['class_name_cn']} conf={d['confidence']:.2%}")
                else:
                    self._log(step, "Observation", f"重检 {rechecked} 个区域，未发现新目标")
            else:
                self._log(step, "Observation", f"二次检测失败: {redetect.get('error', '?')}")

            self.trace.append({
                "step": step,
                "thought": thought,
                "action": "tool_redetect_small",
                "observation": {"new_count": redetect.get("new_count", 0), "rechecked": redetect.get("rechecked", 0)},
            })
            step += 1

        # ============================================
        # Step 4: [重试判断] 检测不理想则调整策略
        # ============================================
        avg_conf = 0
        if total > 0:
            confs = [d["confidence"] for d in detect_result.get("detections", [])]
            avg_conf = sum(confs) / len(confs) if confs else 0

        # 如果检测为空或置信度很低，且还没增强过 → 尝试增强后重检
        if (total == 0 or avg_conf < 0.4) and not enhanced and step < self.max_steps:
            print(f"\n{'='*60}")
            print(f"Step {step}: 重试 — 增强后重新检测")
            print("=" * 60)

            thought = f"检测结果不理想 (count={total}, avg_conf={avg_conf:.2f})，尝试增强后重检"
            self._log(step, "Thought", thought)

            enhance_result = tool_enhance(current_image)
            if enhance_result["success"]:
                current_image = enhance_result["image"]
                enhanced = True
                timings["enhance"] = enhance_result["time_ms"]
                self._log(step, "Action", "tool_enhance() → 成功")

                # 降低阈值重检
                new_conf = max(0.15, conf_threshold - 0.1)
                detect_result = tool_detect(current_image, conf=new_conf)
                timings["detect"] = detect_result.get("time_ms", 0)
                total = detect_result.get("total_count", 0)
                self._log(step, "Observation", f"增强后重检: {total} 个目标 (conf={new_conf})")
            else:
                self._log(step, "Observation", f"增强失败，保持原结果")

            self.trace.append({
                "step": step,
                "thought": thought,
                "action": "retry_enhance_detect",
                "observation": {"total_count": total},
            })
            step += 1

        # ============================================
        # Step: [思考] VLM-YOLO 交叉验证
        # ============================================
        cross_check = None
        if vlm_result.get("success") and vlm_result.get("possible_species") and total > 0 and step <= self.max_steps:
            print(f"\n{'='*60}")
            print(f"Step {step}: VLM-YOLO 交叉验证")
            print("=" * 60)

            vlm_species_raw = vlm_result.get("possible_species", [])
            vlm_species_str = " ".join(str(s) for s in vlm_species_raw)
            yolo_classes = [d["class_name_cn"] for d in detect_result.get("detections", [])]

            # 物种名映射（VLM 可能用不同的名字）
            SPECIES_ALIASES = {
                "海胆": ["海胆", "echinus", "sea urchin", "urchin", "粉红海胆", "紫海胆"],
                "海参": ["海参", "holothurian", "sea cucumber", "cucumber"],
                "海星": ["海星", "starfish", "sea star", "海盘车"],
                "扇贝": ["扇贝", "scallop", "scallops"],
                "水母": ["水母", "jellyfish", "jelly"],
                "鱼": ["鱼", "fish", "鱼类"],
                "鲨鱼": ["鲨鱼", "shark"],
                "魟鱼": ["魟鱼", "stingray", "ray", "蝠鲼", "manta"],
                "珊瑚": ["珊瑚", "coral", "corals"],
                "海龟": ["海龟", "turtle", "sea turtle"],
                "墨鱼": ["墨鱼", "cuttlefish", "鱿鱼", "squid"],
                "章鱼": ["章鱼", "octopus"],
            }

            # 找到 VLM 提到的物种对应的统一类别
            vlm_matched_classes = []
            for canonical, aliases in SPECIES_ALIASES.items():
                for alias in aliases:
                    if alias.lower() in vlm_species_str.lower():
                        vlm_matched_classes.append(canonical)
                        break

            thought = f"VLM 识别: {vlm_species_raw} → 映射为 {vlm_matched_classes}；YOLO 检测: {yolo_classes}"
            self._log(step, "Thought", thought)

            if vlm_matched_classes:
                # 检查 VLM 和 YOLO 是否一致
                overlap = set(vlm_matched_classes) & set(yolo_classes)
                if overlap:
                    cross_check = {"consistent": True, "vlm_species": vlm_matched_classes, "yolo_species": yolo_classes}
                    self._log(step, "Observation", f"✅ VLM 与 YOLO 一致: {overlap}")
                else:
                    cross_check = {
                        "consistent": False,
                        "vlm_species": vlm_matched_classes,
                        "yolo_species": yolo_classes,
                        "warning": f"VLM 认为是 {vlm_matched_classes}，但 YOLO 检测为 {yolo_classes}，结果可能不可靠",
                    }
                    self._log(step, "Observation", f"⚠️ 不一致！VLM={vlm_matched_classes} vs YOLO={yolo_classes}")

                    # 如果 VLM 和 YOLO 不一致，用 VLM 的物种做补充 RAG 验证
                    for vlm_species in vlm_matched_classes[:2]:
                        query = f"{vlm_species} 水下生物 形态特征 栖息环境"
                        rag_result_vlm = tool_rag_search(query, top_k=2)
                        if rag_result_vlm["success"] and rag_result_vlm["count"] > 0:
                            snippet = rag_result_vlm["results"][0].get("content", "")[:100]
                            self._log(step, "  VLM物种验证", f"{vlm_species}: 找到知识 {snippet[:60]}...")
                            verifications.append({
                                "species": f"{vlm_species} (VLM推断)",
                                "confidence": vlm_result.get("confidence", 0.5),
                                "knowledge_found": rag_result_vlm["count"],
                                "assessment": f"VLM 推断为 {vlm_species}，知识库有相关资料：{snippet[:80]}",
                            })

            self.trace.append({
                "step": step,
                "thought": thought,
                "action": "cross_check_vlm_yolo",
                "observation": cross_check or {"skipped": True},
            })
            step += 1

        # ============================================
        # Step 5: [行动] RAG 知识验证
        # ============================================
        if total > 0 and step <= self.max_steps:
            print(f"\n{'='*60}")
            print(f"Step {step}: RAG 知识验证")
            print("=" * 60)

            targets = [d for d in detect_result.get("detections", []) if d.get("confidence", 0) >= 0.4][:3]
            for d in targets:
                cn = d["class_name_cn"]
                en = d["class_name"]
                conf = d["confidence"]
                thought = f"验证检测: {cn} ({en}), 置信度 {conf:.2%}"
                self._log(step, "Thought", thought)

                query = f"{cn} {en} 水下生物 形态特征 栖息环境"
                rag_result = tool_rag_search(query, top_k=2)
                self._log(step, "Action", f"tool_rag_search('{cn}')")

                if rag_result["success"] and rag_result["count"] > 0:
                    snippet = rag_result["results"][0].get("content", "")[:100]
                    assessment = self._assess(cn, conf, rag_result["count"])
                    self._log(step, "Observation", f"找到 {rag_result['count']} 条知识: {snippet[:60]}...")
                else:
                    assessment = f"知识库未找到 {cn} 的信息"
                    self._log(step, "Observation", "未找到相关知识")

                verifications.append({
                    "species": cn,
                    "confidence": conf,
                    "knowledge_found": rag_result.get("count", 0),
                    "assessment": assessment,
                })

            timings["rag"] = sum(v.get("time_ms", 0) for v in [rag_result] if rag_result.get("success", False))
            self.trace.append({
                "step": step,
                "thought": f"验证 {len(targets)} 个检测目标",
                "action": "tool_rag_search",
                "observation": {"verified": len(verifications)},
            })
            step += 1

        # ============================================
        # 生成报告
        # ============================================
        report = self._generate_report(
            image=image,
            degradation=degradation,
            vlm_result=vlm_result,
            cross_check=cross_check,
            enhanced=enhanced,
            enhance_result=enhance_result,
            detect_result=detect_result,
            verifications=verifications,
            timings=timings,
        )

        return {
            "vlm_result": vlm_result,
            "degradation": degradation,
            "enhanced": enhanced,
            "enhance_result": enhance_result,
            "detect_result": detect_result,
            "verifications": verifications,
            "trace": self.trace,
            "report": report,
            "timings": timings,
        }

    def _assess(self, species: str, conf: float, found: int) -> str:
        if conf >= 0.7:
            return f"✅ 高置信度 ({conf:.0%})，知识库佐证 {species} 常见"
        elif conf >= 0.4:
            return f"⚠️ 中等置信度 ({conf:.0%})，建议人工确认"
        else:
            return f"❌ 低置信度 ({conf:.0%})，可能误检"

    def _generate_report(self, image, degradation, vlm_result, cross_check, enhanced, enhance_result,
                         detect_result, verifications, timings) -> str:
        lines = []
        lines.append("# 水下目标检测报告 (Agent ReAct)")
        lines.append("")
        lines.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**图像尺寸**: {image.shape[1]}x{image.shape[0]}")
        lines.append(f"**Agent步数**: {len(self.trace)}")
        lines.append("")

        # VLM 视觉理解
        if vlm_result and vlm_result.get("success"):
            lines.append("## 1. VLM 视觉理解 (Gemini)")
            lines.append("")
            lines.append(f"> {vlm_result.get('description', '')}")
            lines.append("")
            species_hints = vlm_result.get("possible_species", [])
            if species_hints:
                lines.append(f"**VLM 可能物种**: {', '.join(str(s) for s in species_hints[:5])}")
            degr_hints = vlm_result.get("degradation_hints", [])
            if degr_hints:
                lines.append(f"**VLM 退化提示**: {', '.join(str(d) for d in degr_hints[:3])}")
            lines.append("")

        lines.append("## 2. 退化评估")
        lines.append("")
        lines.append(f"| 指标 | 评分 | 评估 |")
        lines.append(f"|------|------|------|")
        lines.append(f"| 色偏 | {degradation['color_cast']} | {degradation['color_issue']} |")
        lines.append(f"| 对比度 | {degradation['contrast']} | {degradation['contrast_issue']} |")
        lines.append(f"| 模糊度 | {degradation['blur']} | {degradation['blur_issue']} |")
        lines.append(f"| **综合** | **{degradation['overall']}** | {degradation['reason']} |")
        lines.append("")

        lines.append("## 3. 增强策略")
        lines.append("")
        if enhanced:
            lines.append(f"- **策略**: MembraneNet 深度增强 (256x256)")
            lines.append(f"- **耗时**: {timings.get('enhance', 0):.0f} ms")
        else:
            lines.append("- **策略**: 未增强")
        lines.append("")

        # 交叉验证
        if cross_check:
            lines.append("## 4. VLM-YOLO 交叉验证")
            lines.append("")
            if cross_check.get("consistent"):
                lines.append(f"✅ **一致**：VLM 和 YOLO 都识别为 {cross_check.get('vlm_species', [])}")
            else:
                lines.append(f"⚠️ **不一致**：VLM 认为是 {cross_check.get('vlm_species', [])}，YOLO 检测为 {cross_check.get('yolo_species', [])}")
                lines.append(f"> {cross_check.get('warning', '')}")
            lines.append("")

        lines.append("## 5. 检测结果")
        lines.append("")
        total = detect_result.get("total_count", 0)
        lines.append(f"- **目标总数**: {total}")
        lines.append(f"- **物种数**: {len(detect_result.get('count_by_class', {}))}")
        lines.append(f"- **检测耗时**: {timings.get('detect', 0):.0f} ms")
        if timings.get("redetect", 0) > 0:
            lines.append(f"- **小目标重检耗时**: {timings['redetect']:.0f} ms")
        lines.append("")

        if total > 0:
            lines.append("| # | 物种 | 英文 | 置信度 | 备注 |")
            lines.append("|---|------|------|--------|------|")
            for i, d in enumerate(detect_result.get("detections", []), 1):
                emoji = "🟢" if d["confidence"] >= 0.7 else ("🟡" if d["confidence"] >= 0.4 else "🔴")
                note = "🔍 二次检测" if d.get("rechecked") else ""
                lines.append(f"| {i} | {d['class_name_cn']} | {d['class_name']} | {emoji} {d['confidence']:.2%} | {note} |")
        lines.append("")

        lines.append("## 6. RAG 知识验证")
        lines.append("")
        if verifications:
            for v in verifications:
                lines.append(f"- **{v['species']}** (conf={v['confidence']:.0%}): {v['assessment']}")
        else:
            lines.append("(未验证)")
        lines.append("")

        lines.append("## 7. ReAct 轨迹")
        lines.append("")
        for t in self.trace:
            lines.append(f"**Step {t['step']}** - {t['thought']}")
            lines.append(f"  - Action: `{t['action']}`")
            obs = t.get("observation", {})
            if isinstance(obs, dict):
                lines.append(f"  - Result: {json.dumps(obs, ensure_ascii=False)[:120]}")
            lines.append("")

        lines.append("## 8. 性能")
        lines.append("")
        total_time = sum(timings.values())
        lines.append(f"- 总耗时: {total_time:.0f} ms")
        for k, v in timings.items():
            lines.append(f"  - {k}: {v:.0f} ms")

        return "\n".join(lines)


# ============================================================
# 入口函数
# ============================================================

def run_agent(image_path: str, output_dir: str = "data/outputs/agent_detection",
              conf: float = 0.25, verbose: bool = True) -> dict:
    """从图片路径运行 Agent"""
    img = np.array(Image.open(image_path).convert("RGB"))

    agent = ReActAgent(max_steps=8, verbose=verbose)
    result = agent.run(img, conf_threshold=conf)

    # 保存报告
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem

    report_path = out / f"report_{stem}.md"
    report_path.write_text(result["report"], encoding="utf-8")

    json_path = out / f"result_{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "degradation": result["degradation"],
            "enhanced": result["enhanced"],
            "detection": result["detect_result"],
            "verifications": result["verifications"],
            "timings": result["timings"],
        }, f, ensure_ascii=False, indent=2, default=str)

    if verbose:
        print(f"\n{'='*60}")
        print(f"报告: {report_path}")
        print(f"数据: {json_path}")
        print(f"{'='*60}")

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Agent驱动的水下目标增强检测")
    parser.add_argument("image", nargs="?", default="data/mrag/examples/shayu.jpg",
                        help="图片路径")
    parser.add_argument("-o", "--output", default="data/outputs/agent_detection")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args()

    run_agent(args.image, args.output, args.conf, not args.quiet)
