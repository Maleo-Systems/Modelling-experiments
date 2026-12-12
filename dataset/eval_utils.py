"""
eval_utils.py
-------------
Shared evaluation metrics for both VLM JSON predictions and YOLO multi-dimensional decoding:
- Safe JSON extraction from raw VLM outputs
- Axis-aligned [xmin, ymin, xmax, ymax] IoU and greedy bipartite matching
- Detection Precision / Recall / F1 and per-attribute accuracy aggregation
"""

import json
import math
import re
from collections import defaultdict
from typing import Sequence

from PIL import Image, ImageChops, ImageDraw

DEFAULT_VLM_ATTRIBUTES = ("shape", "nature", "base_material", "alloy_grade", "magnetic")
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_vlm_json(text: str) -> tuple[list[dict], bool]:
    """
    Parse a VLM response string into a list of object dicts.
    Strips markdown code fences and attempts substring JSON array extraction if needed.
    Returns (objects, is_valid).
    """
    if not isinstance(text, str):
        return [], False

    cleaned = text.strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    candidates = [cleaned]
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            parsed = [parsed]
        if isinstance(parsed, list):
            valid_objs = [item for item in parsed if isinstance(item, dict)]
            if len(valid_objs) == len(parsed):
                return valid_objs, True

    return [], False


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute IoU between two [xmin, ymin, xmax, ymax] bounding boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0

    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _valid_polygon(obj: dict) -> list[list[float]] | None:
    poly = obj.get("polygon")
    if not isinstance(poly, (list, tuple)) or len(poly) < 3:
        return None
    if all(isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in poly):
        try:
            return [[float(pt[0]), float(pt[1])] for pt in poly]
        except (TypeError, ValueError):
            return None
    # Also support flat [x1, y1, x2, y2, ...] if emitted by a model
    if len(poly) >= 6 and len(poly) % 2 == 0 and all(not isinstance(v, (list, tuple)) for v in poly):
        try:
            vals = [float(v) for v in poly]
            return [[vals[i], vals[i + 1]] for i in range(0, len(vals), 2)]
        except (TypeError, ValueError):
            return None
    return None


def _valid_bbox(obj: dict) -> list[float] | None:
    box = obj.get("bbox_2d")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        try:
            return [float(v) for v in box]
        except (TypeError, ValueError):
            return None
    poly = _valid_polygon(obj)
    if poly is not None:
        xs = [pt[0] for pt in poly]
        ys = [pt[1] for pt in poly]
        return [min(xs), min(ys), max(xs), max(ys)]
    return None


def compute_polygon_iou(
    poly_a: Sequence[Sequence[float]],
    poly_b: Sequence[Sequence[float]],
) -> float:
    """Compute rasterized mask IoU between two polygons [[x, y], ...]."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0

    ax = [float(p[0]) for p in poly_a]
    ay = [float(p[1]) for p in poly_a]
    bx = [float(p[0]) for p in poly_b]
    by = [float(p[1]) for p in poly_b]

    ax1, ay1, ax2, ay2 = min(ax), min(ay), max(ax), max(ay)
    bx1, by1, bx2, by2 = min(bx), min(by), max(bx), max(by)
    if min(ax2, bx2) < max(ax1, bx1) or min(ay2, by2) < max(ay1, by1):
        return 0.0

    ux1 = math.floor(min(ax1, bx1))
    uy1 = math.floor(min(ay1, by1))
    ux2 = math.ceil(max(ax2, bx2))
    uy2 = math.ceil(max(ay2, by2))
    w = max(1, ux2 - ux1 + 1)
    h = max(1, uy2 - uy1 + 1)

    # Cap raster canvas size if hallucinated coordinates span huge extents
    max_dim = max(w, h)
    scale = 2048.0 / max_dim if max_dim > 2048 else 1.0
    cw = max(1, int(math.ceil(w * scale)))
    ch = max(1, int(math.ceil(h * scale)))

    pts_a = [((px - ux1) * scale, (py - uy1) * scale) for px, py in zip(ax, ay)]
    pts_b = [((px - ux1) * scale, (py - uy1) * scale) for px, py in zip(bx, by)]

    mask_a = Image.new("1", (cw, ch), 0)
    mask_b = Image.new("1", (cw, ch), 0)
    ImageDraw.Draw(mask_a).polygon(pts_a, fill=1)
    ImageDraw.Draw(mask_b).polygon(pts_b, fill=1)

    inter = sum(ImageChops.logical_and(mask_a, mask_b).histogram()[1:])
    if inter <= 0:
        return 0.0
    union = sum(ImageChops.logical_or(mask_a, mask_b).histogram()[1:])
    return inter / union if union > 0 else 0.0


def match_predictions_to_gt(
    preds: list[dict],
    gts: list[dict],
    iou_threshold: float = 0.5,
    iou_mode: str = "bbox",
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """
    Greedily match predicted objects to ground-truth objects by highest IoU >= iou_threshold.
    `iou_mode` may be 'bbox' (axis-aligned boxes or polygon bounds) or 'polygon' (rasterized mask IoU).
    Returns (matches[(pred_idx, gt_idx, iou)], unmatched_pred_indices, unmatched_gt_indices).
    """
    if iou_mode not in {"bbox", "polygon"}:
        raise ValueError(f"Unsupported iou_mode '{iou_mode}'. Expected 'bbox' or 'polygon'.")

    pairs = []
    for p_idx, p_obj in enumerate(preds):
        p_geom = _valid_polygon(p_obj) if iou_mode == "polygon" else _valid_bbox(p_obj)
        if p_geom is None:
            continue
        for g_idx, g_obj in enumerate(gts):
            g_geom = _valid_polygon(g_obj) if iou_mode == "polygon" else _valid_bbox(g_obj)
            if g_geom is None:
                continue
            iou = compute_polygon_iou(p_geom, g_geom) if iou_mode == "polygon" else compute_iou(p_geom, g_geom)
            if iou >= iou_threshold:
                pairs.append((iou, p_idx, g_idx))

    pairs.sort(key=lambda item: item[0], reverse=True)
    used_p = set()
    used_g = set()
    matches = []

    for iou, p_idx, g_idx in pairs:
        if p_idx in used_p or g_idx in used_g:
            continue
        used_p.add(p_idx)
        used_g.add(g_idx)
        matches.append((p_idx, g_idx, iou))

    unmatched_p = [i for i in range(len(preds)) if i not in used_p]
    unmatched_g = [i for i in range(len(gts)) if i not in used_g]
    return matches, unmatched_p, unmatched_g


def evaluate_dataset_predictions(
    records: list[dict],
    attributes: Sequence[str] = DEFAULT_VLM_ATTRIBUTES,
    iou_threshold: float = 0.5,
    iou_mode: str = "bbox",
) -> dict:
    """
    Evaluate predictions across a dataset split.

    Each item in `records` must contain:
      - "gt_objects": list[dict]
      - "pred_objects": list[dict]
      - "json_valid": bool (optional, defaults to True)
    """
    num_images = len(records)
    json_valid_count = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    matched_ious = []
    attr_correct = defaultdict(int)
    exact_all_correct = 0

    for rec in records:
        if rec.get("json_valid", True):
            json_valid_count += 1
        preds = rec.get("pred_objects", [])
        gts = rec.get("gt_objects", [])

        matches, unmatched_p, unmatched_g = match_predictions_to_gt(
            preds,
            gts,
            iou_threshold=iou_threshold,
            iou_mode=iou_mode,
        )
        total_tp += len(matches)
        total_fp += len(unmatched_p)
        total_fn += len(unmatched_g)

        for p_idx, g_idx, iou in matches:
            matched_ious.append(iou)
            p_obj = preds[p_idx]
            g_obj = gts[g_idx]
            all_ok = True
            for attr in attributes:
                if p_obj.get(attr) == g_obj.get(attr):
                    attr_correct[attr] += 1
                else:
                    all_ok = False
            if all_ok:
                exact_all_correct += 1

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    attr_accuracy = {
        attr: round(attr_correct[attr] / total_tp, 4) if total_tp > 0 else 0.0
        for attr in attributes
    }

    return {
        "num_images": num_images,
        "json_valid_count": json_valid_count,
        "json_validity_rate": round(json_valid_count / num_images, 4) if num_images > 0 else 0.0,
        "iou_mode": iou_mode,
        "iou_threshold": iou_threshold,
        "total_gt": total_tp + total_fn,
        "total_pred": total_tp + total_fp,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_matched_iou": round(sum(matched_ious) / len(matched_ious), 4) if matched_ious else 0.0,
        "exact_all_attributes_accuracy": round(exact_all_correct / total_tp, 4) if total_tp > 0 else 0.0,
        "attribute_accuracy": attr_accuracy,
    }
