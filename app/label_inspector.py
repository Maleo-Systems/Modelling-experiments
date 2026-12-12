"""
label_inspector.py
------------------
Local Streamlit web app to browse aircraft scrap images alongside their
annotated YOLO polygons / areas of interest, edit polygon coordinates
interactively, merge touching clusters into bulk regions, and log label reviews.

Run:
    streamlit run app/label_inspector.py
"""

from __future__ import annotations

import base64
import html
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.prepare_polygon_dataset import export_polygon_dataset
from dataset.vlm_loader import IMAGE_EXTENSIONS, dedupe_polygon_ring, polygon_to_bbox

SCHEMA_PATH = REPO_ROOT / "dataset" / "dimensions_schema.json"

# Distinct high-contrast RGB palette per class ID 0..8
CLASS_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (59, 130, 246),   # Blue - CFRP
    1: (168, 85, 247),   # Purple - Rene41
    2: (20, 184, 166),   # Teal - Ti-6Al-4V
    3: (34, 197, 94),    # Green - Al 6061
    4: (239, 68, 68),    # Red - Steel 300M
    5: (249, 115, 22),   # Orange - Steel 15-5PH
    6: (234, 179, 8),    # Amber - Al 2024
    7: (236, 72, 153),   # Pink - Al 7075
    8: (6, 182, 212),    # Cyan - Al 7050
}


def discover_datasets(repo_root: Path = REPO_ROOT) -> dict[str, Path]:
    """Return available dataset directories under `dataset/` containing images and labels."""
    dataset_root = repo_root / "dataset"
    found: dict[str, Path] = {}
    if not dataset_root.exists():
        return found

    preferred_order = [
        "Cleaned_Training_Data",
        "Cleaned_Polygon_VLM_Data",
        "Training_Data_CopyPaste",
    ]
    candidates = sorted(
        (p for p in dataset_root.iterdir() if p.is_dir() and (p / "images").exists() and (p / "labels").exists()),
        key=lambda p: (preferred_order.index(p.name) if p.name in preferred_order else 99, p.name),
    )
    for path in candidates:
        found[path.name] = path
    return found


def load_schema(schema_path: Path = SCHEMA_PATH) -> dict[str, dict[str, Any]]:
    """Load class taxonomy metadata keyed by string class ID."""
    return json.loads(schema_path.read_text(encoding="utf-8"))["classes"]


def _build_object_record(
    index: int,
    cid: int,
    pts: list[list[int]],
    img_w: int,
    img_h: int,
    schema: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    bbox = polygon_to_bbox(pts)
    area_px = 0.0
    for i in range(len(pts)):
        x_a, y_a = pts[i]
        x_b, y_b = pts[(i + 1) % len(pts)]
        area_px += (x_a * y_b) - (x_b * y_a)
    area_pct = (0.5 * abs(area_px) / max(1, img_w * img_h)) * 100.0

    meta = schema.get(str(cid), {})
    return {
        "index": index,
        "class_id": cid,
        "raw_name": meta.get("raw_name", f"class_{cid}"),
        "shape": meta.get("shape_form", "Unknown"),
        "nature": meta.get("nature", "Unknown"),
        "base_material": meta.get("base_material", "Unknown"),
        "alloy_grade": meta.get("alloy_grade", "Unknown"),
        "magnetic": meta.get("magnetic", False),
        "polygon": pts,
        "bbox_2d": bbox,
        "num_vertices": len(pts),
        "area_pct": round(area_pct, 2),
    }


def parse_yolo_polygon_file(
    lbl_path: Path,
    img_w: int,
    img_h: int,
    schema: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Parse normalized YOLO polygon lines into pixel-space object records."""
    if not lbl_path.exists():
        return []

    objects: list[dict[str, Any]] = []
    for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        coords = [float(v) for v in parts[1:]]
        if len(coords) < 4 or len(coords) % 2 != 0:
            continue

        xs = coords[0::2]
        ys = coords[1::2]
        if len(coords) >= 6:
            pts = dedupe_polygon_ring([
                [
                    max(0, min(img_w, int(round(min(1.0, max(0.0, xs[i])) * img_w)))),
                    max(0, min(img_h, int(round(min(1.0, max(0.0, ys[i])) * img_h)))),
                ]
                for i in range(len(xs))
            ])
        else:
            x1 = max(0, min(img_w, int(round(min(xs) * img_w))))
            y1 = max(0, min(img_h, int(round(min(ys) * img_h))))
            x2 = max(0, min(img_w, int(round(max(xs) * img_w))))
            y2 = max(0, min(img_h, int(round(max(ys) * img_h))))
            pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

        objects.append(_build_object_record(len(objects) + 1, cid, pts, img_w, img_h, schema))
    return objects


def save_yolo_polygon_file(
    lbl_path: Path,
    polygons: list[dict[str, Any]],
    img_w: int,
    img_h: int,
) -> int:
    """Write pixel-space polygon dicts `[{'class_id': int, 'polygon': [[x, y], ...]}]` to YOLO .txt."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({img_w}, {img_h})")

    lines: list[str] = []
    for item in polygons:
        pts = item.get("polygon", [])
        if len(pts) < 3:
            continue
        cid = int(item.get("class_id", 0))
        clamped = dedupe_polygon_ring([
            [
                max(0, min(img_w, int(round(float(pt[0]))))),
                max(0, min(img_h, int(round(float(pt[1]))))),
            ]
            for pt in pts
        ])
        if len(clamped) < 3:
            continue
        norm_tokens = [f"{pt[0] / img_w:.6f} {pt[1] / img_h:.6f}" for pt in clamped]
        lines.append(f"{cid} " + " ".join(norm_tokens))

    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return len(lines)


def merge_same_class_polygons(
    objects: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    schema: dict[str, dict[str, Any]],
    gap_px: int = 12,
    approx_eps_ratio: float = 0.004,
) -> list[dict[str, Any]]:
    """Merge touching or nearby same-class polygons into bulk contour polygons via morphological closing."""
    if not objects or img_w <= 0 or img_h <= 0:
        return objects

    scale = min(1.0, 1024.0 / max(img_w, img_h))
    mask_w = max(16, int(round(img_w * scale)))
    mask_h = max(16, int(round(img_h * scale)))

    by_cid: dict[int, list[dict[str, Any]]] = {}
    for obj in objects:
        by_cid.setdefault(int(obj["class_id"]), []).append(obj)

    merged: list[dict[str, Any]] = []
    kernel_size = max(1, int(round(gap_px * scale)) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    for cid, group in by_cid.items():
        if len(group) == 1:
            pts = group[0]["polygon"]
            merged.append(_build_object_record(len(merged) + 1, cid, pts, img_w, img_h, schema))
            continue

        mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
        for obj in group:
            scaled_pts = np.array(
                [[int(round(pt[0] * scale)), int(round(pt[1] * scale))] for pt in obj["polygon"]],
                dtype=np.int32,
            )
            if len(scaled_pts) >= 3:
                cv2.fillPoly(mask, [scaled_pts], 255)

        if gap_px > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if len(cnt) < 3 or cv2.contourArea(cnt) < 9.0:
                continue
            perim = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, approx_eps_ratio * perim, True)
            pts = dedupe_polygon_ring([
                [
                    max(0, min(img_w, int(round(float(p[0][0]) / scale)))),
                    max(0, min(img_h, int(round(float(p[0][1]) / scale)))),
                ]
                for p in approx
            ])
            if len(pts) >= 3:
                merged.append(_build_object_record(len(merged) + 1, cid, pts, img_w, img_h, schema))

    return merged


def scan_dataset_items(dataset_dir: Path, schema: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect lightweight index entries for all train/val images in `dataset_dir`."""
    items: list[dict[str, Any]] = []
    for split in ("train", "val"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.exists():
            continue
        img_files = sorted(
            (p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name,
        )
        for img_path in img_files:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            cids: list[int] = []
            obj_count = 0
            vert_count = 0
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cids.append(int(parts[0]))
                        obj_count += 1
                        vert_count += (len(parts) - 1) // 2

            unique_cids = sorted(set(cids))
            shapes = sorted({schema.get(str(c), {}).get("shape_form", "Unknown") for c in unique_cids})
            materials = sorted({schema.get(str(c), {}).get("base_material", "Unknown") for c in unique_cids})
            items.append({
                "key": f"{split}/{img_path.stem}",
                "id": img_path.stem,
                "split": split,
                "img_path": img_path,
                "lbl_path": lbl_path,
                "class_ids": unique_cids,
                "shapes": shapes,
                "materials": materials,
                "object_count": obj_count,
                "vertex_count": vert_count,
            })
    return items


def encode_image_data_uri(image: Image.Image, max_preview_dim: int = 1280) -> tuple[str, int, int]:
    """Encode PIL image to a JPEG base64 data URI scaled cleanly for browser canvas rendering."""
    preview = image.convert("RGB")
    if max(preview.size) > max_preview_dim:
        preview = preview.copy()
        preview.thumbnail((max_preview_dim, max_preview_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", preview.width, preview.height


def _draw_dashed_rect(draw: ImageDraw.ImageDraw, bbox: list[int], color: tuple[int, int, int, int], width: int) -> None:
    x1, y1, x2, y2 = bbox
    dash = max(6, width * 3)
    for x in range(x1, x2, dash * 2):
        draw.line([(x, y1), (min(x + dash, x2), y1)], fill=color, width=width)
        draw.line([(x, y2), (min(x + dash, x2), y2)], fill=color, width=width)
    for y in range(y1, y2, dash * 2):
        draw.line([(x1, y), (x1, min(y + dash, y2))], fill=color, width=width)
        draw.line([(x2, y), (x2, min(y + dash, y2))], fill=color, width=width)


def render_annotated_image(
    image: Image.Image,
    objects: list[dict[str, Any]],
    *,
    show_polygons: bool = True,
    show_vertices: bool = True,
    show_bboxes: bool = False,
    show_labels: bool = True,
    fill_opacity: float = 0.28,
    line_width: int = 3,
    highlight_index: int | None = None,
) -> Image.Image:
    """Draw polygon areas of interest, vertices, bboxes, and object tags onto a copy of `image`."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    fill_draw = ImageDraw.Draw(overlay, "RGBA")
    line_draw = ImageDraw.Draw(overlay, "RGBA")
    font = ImageFont.load_default()

    fill_alpha = max(0, min(255, int(round(fill_opacity * 255))))
    scaled_width = max(1, int(round(line_width * max(1.0, max(base.size) / 900.0))))
    vertex_r = max(3, scaled_width + 1)

    for obj in objects:
        if highlight_index is not None and obj["index"] != highlight_index:
            continue
        rgb = CLASS_PALETTE.get(obj["class_id"], (59, 130, 246))
        pts = [tuple(p) for p in obj["polygon"]]

        if show_polygons and len(pts) >= 3:
            fill_draw.polygon(pts, fill=(rgb[0], rgb[1], rgb[2], fill_alpha))
            line_draw.polygon(pts, outline=(rgb[0], rgb[1], rgb[2], 245), width=scaled_width)

        if show_vertices:
            for vx, vy in pts:
                line_draw.ellipse(
                    [vx - vertex_r, vy - vertex_r, vx + vertex_r, vy + vertex_r],
                    fill=(255, 255, 255, 245),
                    outline=(rgb[0], rgb[1], rgb[2], 255),
                    width=max(1, scaled_width // 2),
                )

        if show_bboxes:
            _draw_dashed_rect(line_draw, obj["bbox_2d"], (rgb[0], rgb[1], rgb[2], 235), max(1, scaled_width - 1))

        if show_labels:
            bx1, by1, _, _ = obj["bbox_2d"]
            tag = f"#{obj['index']} {obj['shape']} | {obj['alloy_grade']}"
            tb = line_draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            lx = max(0, min(base.width - tw - 10, bx1))
            ly = max(0, by1 - th - 8)
            line_draw.rectangle([lx, ly, lx + tw + 8, ly + th + 6], fill=(rgb[0], rgb[1], rgb[2], 225))
            line_draw.text((lx + 4, ly + 3), tag, fill=(255, 255, 255, 255), font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def load_review_log(log_path: Path) -> dict[str, dict[str, str]]:
    """Load per-image review status dictionary from disk."""
    if not log_path.exists():
        return {}
    try:
        data = json.loads(log_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def save_review_log(log_path: Path, reviews: dict[str, dict[str, str]]) -> None:
    """Persist per-image review status dictionary to disk."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(reviews, indent=2) + "\n", encoding="utf-8")


_POLYGON_EDITOR_HTML = """
<div class="pe-wrap">
  <div class="pe-toolbar">
    <button type="button" class="pe-btn pe-active" data-role="mode-edit">Select / Edit Vertex</button>
    <button type="button" class="pe-btn" data-role="mode-draw">+ Draw New Polygon</button>
    <button type="button" class="pe-btn pe-accent" data-role="finish-draw" style="display:none;">Finish Polygon</button>
    <select class="pe-select" data-role="poly-select"></select>
    <select class="pe-select" data-role="class-select"></select>
    <button type="button" class="pe-btn" data-role="undo">Undo</button>
    <button type="button" class="pe-btn pe-danger" data-role="delete-poly">Delete Polygon</button>
    <button type="button" class="pe-btn" data-role="reset-all">Reset</button>
    <button type="button" class="pe-btn pe-save" data-role="save-btn">Save Coordinates</button>
  </div>
  <div class="pe-hint" data-role="hint">
    Drag white handles to move vertices · Click an edge to insert a vertex · Right-click (or Alt+Click) a vertex to remove it · Click inside a polygon to select it
  </div>
  <div class="pe-canvas-box">
    <canvas data-role="canvas"></canvas>
  </div>
</div>
"""

_POLYGON_EDITOR_CSS = """
.pe-wrap { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #e4e4e7; }
.pe-toolbar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 6px; }
.pe-btn {
  padding: 5px 10px; border-radius: 6px; border: 1px solid #3f3f46; background: #18181b;
  color: #f4f4f5; font-size: 12px; font-weight: 500; cursor: pointer;
}
.pe-btn:hover { background: #27272a; }
.pe-btn.pe-active { background: #2563eb; border-color: #2563eb; color: #fff; }
.pe-btn.pe-accent { background: #0d9488; border-color: #0d9488; color: #fff; }
.pe-btn.pe-danger { border-color: #991b1b; color: #fca5a5; }
.pe-btn.pe-danger:hover { background: #7f1d1d; color: #fff; }
.pe-btn.pe-save { background: #16a34a; border-color: #16a34a; color: #fff; font-weight: 600; margin-left: auto; }
.pe-btn.pe-save:hover { background: #15803d; }
.pe-select {
  padding: 5px 8px; border-radius: 6px; border: 1px solid #3f3f46;
  background: #18181b; color: #f4f4f5; font-size: 12px; max-width: 220px;
}
.pe-hint { font-size: 11.5px; color: #a1a1aa; margin-bottom: 6px; }
.pe-canvas-box { border: 1px solid #3f3f46; border-radius: 8px; overflow: hidden; background: #09090b; display: inline-block; max-width: 100%; }
canvas { display: block; max-width: 100%; height: auto; cursor: crosshair; }
"""

_POLYGON_EDITOR_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  const cfg = data || {};
  const origW = cfg.origW || 1;
  const origH = cfg.origH || 1;
  const palette = cfg.palette || {};
  const classOptions = cfg.classes || [];
  const fillAlpha = typeof cfg.fillOpacity === 'number' ? cfg.fillOpacity : 0.28;
  const strokeWidth = typeof cfg.lineWidth === 'number' ? cfg.lineWidth : 2.5;
  const showLabels = cfg.showLabels !== false;
  const showVertices = cfg.showVertices !== false;
  const showBBoxes = !!cfg.showBBoxes;

  const canvas = parentElement.querySelector('[data-role="canvas"]');
  const ctx = canvas.getContext('2d');
  const btnEdit = parentElement.querySelector('[data-role="mode-edit"]');
  const btnDraw = parentElement.querySelector('[data-role="mode-draw"]');
  const btnFinish = parentElement.querySelector('[data-role="finish-draw"]');
  const polySelect = parentElement.querySelector('[data-role="poly-select"]');
  const classSelect = parentElement.querySelector('[data-role="class-select"]');
  const btnUndo = parentElement.querySelector('[data-role="undo"]');
  const btnDelete = parentElement.querySelector('[data-role="delete-poly"]');
  const btnReset = parentElement.querySelector('[data-role="reset-all"]');
  const btnSave = parentElement.querySelector('[data-role="save-btn"]');
  const hintEl = parentElement.querySelector('[data-role="hint"]');

  const initialPolys = JSON.parse(JSON.stringify(cfg.polygons || []));
  let polygons = JSON.parse(JSON.stringify(initialPolys));
  let history = [];
  let mode = 'edit';
  let selectedIdx = polygons.length > 0 ? 0 : -1;
  let draftPts = [];
  let hoverPt = null;
  let hoverEdge = null;
  let dragState = null;
  let dirty = false;

  const bgImg = new Image();
  let imgReady = false;
  bgImg.onload = () => {
    canvas.width = cfg.previewW || bgImg.naturalWidth || 800;
    canvas.height = cfg.previewH || bgImg.naturalHeight || 600;
    imgReady = true;
    draw();
  };
  bgImg.src = cfg.imageUri || '';

  function clonePolys() {
    return JSON.parse(JSON.stringify(polygons));
  }

  function pushHistory() {
    history.push(clonePolys());
    if (history.length > 40) history.shift();
    dirty = true;
    updateSaveLabel();
  }

  function updateSaveLabel() {
    btnSave.textContent = dirty ? 'Save Coordinates *' : 'Save Coordinates';
  }

  function colorForClass(cid) {
    const c = palette[String(cid)] || [59, 130, 246];
    return c;
  }

  function populateClassSelect() {
    classSelect.innerHTML = '';
    for (const item of classOptions) {
      const opt = document.createElement('option');
      opt.value = String(item.id);
      opt.textContent = item.label;
      classSelect.appendChild(opt);
    }
    if (selectedIdx >= 0 && polygons[selectedIdx]) {
      classSelect.value = String(polygons[selectedIdx].class_id);
    }
  }

  function populatePolySelect() {
    polySelect.innerHTML = '';
    if (polygons.length === 0) {
      const opt = document.createElement('option');
      opt.value = '-1';
      opt.textContent = 'No polygons';
      polySelect.appendChild(opt);
      selectedIdx = -1;
      return;
    }
    if (selectedIdx < 0 || selectedIdx >= polygons.length) selectedIdx = 0;
    polygons.forEach((p, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      const clsItem = classOptions.find((c) => c.id === p.class_id);
      const clsLabel = clsItem ? clsItem.short : ('Class ' + p.class_id);
      opt.textContent = `#${idx + 1} ${clsLabel} (${p.polygon.length}v)`;
      polySelect.appendChild(opt);
    });
    polySelect.value = String(selectedIdx);
    if (polygons[selectedIdx]) {
      classSelect.value = String(polygons[selectedIdx].class_id);
    }
  }

  function toCanvas(pt) {
    return [pt[0] * (canvas.width / origW), pt[1] * (canvas.height / origH)];
  }

  function toOrig(cx, cy) {
    return [
      Math.max(0, Math.min(origW, Math.round(cx * (origW / canvas.width)))),
      Math.max(0, Math.min(origH, Math.round(cy * (origH / canvas.height)))),
    ];
  }

  function getCanvasPos(ev) {
    const rect = canvas.getBoundingClientRect();
    const sx = canvas.width / Math.max(1, rect.width);
    const sy = canvas.height / Math.max(1, rect.height);
    return [(ev.clientX - rect.left) * sx, (ev.clientY - rect.top) * sy];
  }

  function dist2(a, b) {
    const dx = a[0] - b[0], dy = a[1] - b[1];
    return dx * dx + dy * dy;
  }

  function pointToSegDist(p, a, b) {
    const l2 = dist2(a, b);
    if (l2 === 0) return { dist: Math.hypot(p[0] - a[0], p[1] - a[1]), proj: a };
    let t = ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / l2;
    t = Math.max(0, Math.min(1, t));
    const proj = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
    return { dist: Math.hypot(p[0] - proj[0], p[1] - proj[1]), proj };
  }

  function pointInPolygon(pt, ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const xi = ring[i][0], yi = ring[i][1];
      const xj = ring[j][0], yj = ring[j][1];
      const intersect = ((yi > pt[1]) !== (yj > pt[1])) &&
        (pt[0] < ((xj - xi) * (pt[1] - yi)) / ((yj - yi) || 1e-9) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function findHitVertex(cx, cy) {
    const thresh2 = 10 * 10;
    const order = selectedIdx >= 0 ? [selectedIdx, ...polygons.map((_, i) => i).filter(i => i !== selectedIdx)] : polygons.map((_, i) => i);
    for (const pIdx of order) {
      const pts = polygons[pIdx].polygon;
      for (let vIdx = 0; vIdx < pts.length; vIdx++) {
        if (dist2([cx, cy], toCanvas(pts[vIdx])) <= thresh2) {
          return { pIdx, vIdx };
        }
      }
    }
    return null;
  }

  function findHitEdge(cx, cy) {
    if (selectedIdx < 0 || !polygons[selectedIdx]) return null;
    const pts = polygons[selectedIdx].polygon;
    let best = null;
    for (let i = 0; i < pts.length; i++) {
      const a = toCanvas(pts[i]);
      const b = toCanvas(pts[(i + 1) % pts.length]);
      const res = pointToSegDist([cx, cy], a, b);
      if (res.dist <= 8 && (!best || res.dist < best.dist)) {
        best = { pIdx: selectedIdx, insertIdx: i + 1, proj: res.proj, dist: res.dist };
      }
    }
    return best;
  }

  function setMode(nextMode) {
    mode = nextMode;
    draftPts = [];
    btnEdit.classList.toggle('pe-active', mode === 'edit');
    btnDraw.classList.toggle('pe-active', mode === 'draw');
    btnFinish.style.display = mode === 'draw' ? 'inline-block' : 'none';
    hintEl.textContent = mode === 'draw'
      ? 'Click to place polygon vertices · Click near the first point, double-click, or press Finish Polygon to close · Esc cancels'
      : 'Drag white handles to move vertices · Click an edge to insert a vertex · Right-click (or Alt+Click) a vertex to remove it · Click inside a polygon to select it';
    draw();
  }

  function draw() {
    if (!imgReady) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bgImg, 0, 0, canvas.width, canvas.height);

    polygons.forEach((item, pIdx) => {
      const pts = item.polygon.map(toCanvas);
      if (pts.length < 3) return;
      const [r, g, b] = colorForClass(item.class_id);
      const isSel = pIdx === selectedIdx;

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = `rgba(${r},${g},${b},${isSel ? Math.min(0.45, fillAlpha + 0.1) : fillAlpha})`;
      ctx.fill();
      ctx.lineWidth = isSel ? strokeWidth + 1.5 : strokeWidth;
      ctx.strokeStyle = isSel ? '#ffffff' : `rgb(${r},${g},${b})`;
      ctx.stroke();
      if (isSel) {
        ctx.lineWidth = strokeWidth;
        ctx.strokeStyle = `rgb(${r},${g},${b})`;
        ctx.stroke();
      }

      if (showBBoxes) {
        const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = `rgb(${r},${g},${b})`;
        ctx.strokeRect(Math.min(...xs), Math.min(...ys), Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
        ctx.setLineDash([]);
      }

      if (showVertices) {
        pts.forEach((pt, vIdx) => {
          const isHov = hoverPt && hoverPt.pIdx === pIdx && hoverPt.vIdx === vIdx;
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], isHov ? 7 : (isSel ? 5 : 4), 0, Math.PI * 2);
          ctx.fillStyle = isHov ? '#fde047' : '#ffffff';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = `rgb(${r},${g},${b})`;
          ctx.stroke();
        });
      }

      if (showLabels) {
        const minX = Math.max(2, Math.min(...pts.map(p => p[0])));
        const minY = Math.max(16, Math.min(...pts.map(p => p[1])) - 4);
        const clsItem = classOptions.find((c) => c.id === item.class_id);
        const label = `#${pIdx + 1} ${clsItem ? clsItem.short : item.class_id}`;
        ctx.font = 'bold 12px sans-serif';
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = `rgba(${r},${g},${b},0.9)`;
        ctx.fillRect(minX, minY - 14, tw + 10, 18);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, minX + 5, minY - 1);
      }
      ctx.restore();
    });

    if (mode === 'edit' && hoverEdge && !hoverPt) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(hoverEdge.proj[0], hoverEdge.proj[1], 5, 0, Math.PI * 2);
      ctx.fillStyle = '#38bdf8';
      ctx.fill();
      ctx.restore();
    }

    if (mode === 'draw' && draftPts.length > 0) {
      const cpts = draftPts.map(toCanvas);
      const cid = Number(classSelect.value || 0);
      const [r, g, b] = colorForClass(cid);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(cpts[0][0], cpts[0][1]);
      for (let i = 1; i < cpts.length; i++) ctx.lineTo(cpts[i][0], cpts[i][1]);
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = `rgb(${r},${g},${b})`;
      ctx.stroke();
      cpts.forEach((pt, idx) => {
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], idx === 0 ? 7 : 4.5, 0, Math.PI * 2);
        ctx.fillStyle = idx === 0 ? '#22c55e' : '#ffffff';
        ctx.fill();
        ctx.stroke();
      });
      ctx.restore();
    }
  }

  function finishDraftPolygon() {
    if (draftPts.length < 3) return;
    pushHistory();
    const cid = Number(classSelect.value || 0);
    polygons.push({ class_id: cid, polygon: draftPts });
    selectedIdx = polygons.length - 1;
    draftPts = [];
    populatePolySelect();
    setMode('edit');
  }

  canvas.addEventListener('contextmenu', (ev) => ev.preventDefault());

  canvas.addEventListener('mousedown', (ev) => {
    const [cx, cy] = getCanvasPos(ev);
    if (mode === 'draw') {
      if (ev.button === 2) {
        draftPts.pop();
        draw();
        return;
      }
      if (draftPts.length >= 3 && dist2([cx, cy], toCanvas(draftPts[0])) <= 144) {
        finishDraftPolygon();
        return;
      }
      draftPts.push(toOrig(cx, cy));
      draw();
      return;
    }

    const hitV = findHitVertex(cx, cy);
    if (hitV) {
      if (ev.button === 2 || ev.altKey) {
        if (polygons[hitV.pIdx].polygon.length > 3) {
          pushHistory();
          polygons[hitV.pIdx].polygon.splice(hitV.vIdx, 1);
          selectedIdx = hitV.pIdx;
          populatePolySelect();
          draw();
        }
        return;
      }
      pushHistory();
      selectedIdx = hitV.pIdx;
      populatePolySelect();
      dragState = { pIdx: hitV.pIdx, vIdx: hitV.vIdx };
      draw();
      return;
    }

    const edge = findHitEdge(cx, cy);
    if (edge && ev.button === 0) {
      pushHistory();
      const newPt = toOrig(edge.proj[0], edge.proj[1]);
      polygons[edge.pIdx].polygon.splice(edge.insertIdx, 0, newPt);
      populatePolySelect();
      dragState = { pIdx: edge.pIdx, vIdx: edge.insertIdx };
      draw();
      return;
    }

    const origPt = toOrig(cx, cy);
    for (let i = polygons.length - 1; i >= 0; i--) {
      if (pointInPolygon(origPt, polygons[i].polygon)) {
        selectedIdx = i;
        populatePolySelect();
        draw();
        return;
      }
    }
  });

  canvas.addEventListener('dblclick', () => {
    if (mode === 'draw' && draftPts.length >= 3) {
      finishDraftPolygon();
    }
  });

  const onMouseMove = (ev) => {
    const [cx, cy] = getCanvasPos(ev);
    if (dragState) {
      polygons[dragState.pIdx].polygon[dragState.vIdx] = toOrig(cx, cy);
      draw();
      return;
    }
    if (mode === 'edit') {
      hoverPt = findHitVertex(cx, cy);
      hoverEdge = hoverPt ? null : findHitEdge(cx, cy);
      draw();
    }
  };

  const onMouseUp = () => {
    if (dragState) {
      dragState = null;
      populatePolySelect();
      draw();
    }
  };

  const onKeyDown = (ev) => {
    if (mode === 'draw') {
      if (ev.key === 'Escape') {
        setMode('edit');
      } else if (ev.key === 'Backspace') {
        draftPts.pop();
        draw();
      } else if (ev.key === 'Enter' && draftPts.length >= 3) {
        finishDraftPolygon();
      }
    }
  };

  canvas.addEventListener('mousemove', onMouseMove);
  window.addEventListener('mouseup', onMouseUp);
  window.addEventListener('keydown', onKeyDown);

  btnEdit.onclick = () => setMode('edit');
  btnDraw.onclick = () => setMode('draw');
  btnFinish.onclick = () => finishDraftPolygon();

  polySelect.onchange = () => {
    selectedIdx = Number(polySelect.value);
    if (selectedIdx >= 0 && polygons[selectedIdx]) {
      classSelect.value = String(polygons[selectedIdx].class_id);
    }
    draw();
  };

  classSelect.onchange = () => {
    if (selectedIdx >= 0 && polygons[selectedIdx] && mode === 'edit') {
      pushHistory();
      polygons[selectedIdx].class_id = Number(classSelect.value);
      populatePolySelect();
      draw();
    }
  };

  btnUndo.onclick = () => {
    if (history.length > 0) {
      polygons = history.pop();
      if (selectedIdx >= polygons.length) selectedIdx = polygons.length - 1;
      populatePolySelect();
      draw();
    }
  };

  btnDelete.onclick = () => {
    if (selectedIdx >= 0 && polygons[selectedIdx]) {
      pushHistory();
      polygons.splice(selectedIdx, 1);
      selectedIdx = polygons.length > 0 ? Math.min(selectedIdx, polygons.length - 1) : -1;
      populatePolySelect();
      draw();
    }
  };

  btnReset.onclick = () => {
    polygons = JSON.parse(JSON.stringify(initialPolys));
    history = [];
    selectedIdx = polygons.length > 0 ? 0 : -1;
    dirty = false;
    updateSaveLabel();
    populatePolySelect();
    setMode('edit');
  };

  btnSave.onclick = () => {
    dirty = false;
    updateSaveLabel();
    setTriggerValue('saved_polygons', JSON.stringify(polygons));
  };

  populateClassSelect();
  populatePolySelect();
  updateSaveLabel();

  return () => {
    canvas.removeEventListener('mousemove', onMouseMove);
    window.removeEventListener('mouseup', onMouseUp);
    window.removeEventListener('keydown', onKeyDown);
  };
}
"""


def _get_polygon_editor_component():
    import streamlit as st

    @st.cache_resource
    def _register():
        return st.components.v2.component(
            "aircraft_scrap_polygon_editor",
            html=_POLYGON_EDITOR_HTML,
            css=_POLYGON_EDITOR_CSS,
            js=_POLYGON_EDITOR_JS,
        )

    return _register()


def _inject_styles(is_dark: bool) -> None:
    import streamlit as st

    bg = "#09090b" if is_dark else "#ffffff"
    bg_subtle = "#111115" if is_dark else "#f9fafb"
    card = "#0c0c0f" if is_dark else "#ffffff"
    border = "#27272a" if is_dark else "#e4e4e7"
    border_subtle = "#18181b" if is_dark else "#f0f0f2"
    text = "#fafafa" if is_dark else "#09090b"
    text_muted = "#a1a1aa" if is_dark else "#71717a"
    green = "#22c55e" if is_dark else "#16a34a"
    green_bg = "rgba(34,197,94,0.14)" if is_dark else "rgba(22,163,74,0.09)"
    red = "#ef4444" if is_dark else "#dc2626"
    red_bg = "rgba(239,68,68,0.14)" if is_dark else "rgba(220,38,38,0.09)"
    amber = "#f59e0b" if is_dark else "#d97706"
    amber_bg = "rgba(245,158,11,0.14)" if is_dark else "rgba(217,119,6,0.09)"

    st.markdown(
        f"""
        <style>
        :root {{
            --bg: {bg}; --bg-subtle: {bg_subtle}; --card: {card};
            --border: {border}; --border-subtle: {border_subtle};
            --text: {text}; --text-muted: {text_muted};
            --green: {green}; --green-bg: {green_bg};
            --red: {red}; --red-bg: {red_bg};
            --amber: {amber}; --amber-bg: {amber_bg};
        }}
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], section[data-testid="stMain"] {{
            background-color: var(--bg) !important;
            color: var(--text) !important;
        }}
        .block-container {{
            padding: 1.5rem 2rem 2.5rem !important;
            max-width: 1440px !important;
        }}
        #MainMenu, footer, .stDeployButton {{ display: none !important; }}
        .metric-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
        }}
        .metric-label {{ font-size: 0.78rem; color: var(--text-muted); font-weight: 500; }}
        .metric-value {{ font-size: 1.55rem; font-weight: 700; color: var(--text); }}
        .data-table {{ width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.8rem; }}
        .data-table th {{
            text-align: left; padding: 0.5rem 0.6rem; color: var(--text-muted);
            font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em;
            border-bottom: 1px solid var(--border);
        }}
        .data-table td {{
            padding: 0.5rem 0.6rem; color: var(--text); border-bottom: 1px solid var(--border-subtle);
        }}
        .badge {{ display: inline-block; padding: 2px 9px; border-radius: 6px; font-size: 0.72rem; font-weight: 600; }}
        .badge-green {{ color: var(--green); background: var(--green-bg); }}
        .badge-red {{ color: var(--red); background: var(--red-bg); }}
        .badge-amber {{ color: var(--amber); background: var(--amber-bg); }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value: str) -> str:
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(value)}</div>'
        f"</div>"
    )


def run_app() -> None:
    """Launch the Streamlit polygon label inspection & editing UI."""
    import pandas as pd
    import streamlit as st

    st.set_page_config(
        page_title="Scrap Polygon Label Validator & Editor",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "theme" not in st.session_state:
        st.session_state.theme = "light"
    if "sample_idx" not in st.session_state:
        st.session_state.sample_idx = 0
    if "edit_rev" not in st.session_state:
        st.session_state.edit_rev = 0

    is_dark = st.session_state.theme == "dark"
    _inject_styles(is_dark)

    datasets = discover_datasets(REPO_ROOT)
    if not datasets:
        st.error("No YOLO datasets with images/ and labels/ found under dataset/.")
        return

    schema = load_schema(SCHEMA_PATH)

    h_left, h_right = st.columns([8, 1])
    with h_left:
        st.markdown("## ◆ Aircraft Scrap Polygon Validator & Editor")
        st.caption("Browse images, drag/draw/merge polygon boundaries, save directly to YOLO labels, and track reviews.")
    with h_right:
        if st.button("🌙 Dark" if not is_dark else "☀️ Light", width="stretch"):
            st.session_state.theme = "dark" if not is_dark else "light"
            st.rerun()

    with st.sidebar:
        st.subheader("Dataset & Filters")
        dataset_name = st.selectbox("Dataset Folder", list(datasets.keys()))
        dataset_dir = datasets[dataset_name]
        review_log_path = dataset_dir / "review_log.json"
        reviews = load_review_log(review_log_path)

        all_items = scan_dataset_items(dataset_dir, schema)
        split_filter = st.radio("Split", ["all", "train", "val"], horizontal=True)

        class_options = {"All classes": None}
        for cid, info in sorted(schema.items(), key=lambda kv: int(kv[0])):
            class_options[f"{cid}: {info['shape_form']} | {info['alloy_grade']}"] = int(cid)
        selected_class_label = st.selectbox("Class Filter", list(class_options.keys()))
        class_filter = class_options[selected_class_label]

        shape_values = ["All shapes"] + sorted({info["shape_form"] for info in schema.values()})
        shape_filter = st.selectbox("Shape Filter", shape_values)

        review_filter = st.selectbox("Review Status", ["All", "Unreviewed", "Approved", "Flagged"])
        min_objects = st.slider("Min Objects in Image", min_value=0, max_value=25, value=0)
        search_query = st.text_input("Filename Search", placeholder="e.g. Rene41_18 or 300M_146").strip().lower()

        st.divider()
        st.subheader("Overlay & Sync")
        view_mode = st.radio("Mode", ["Interactive Editor", "Side-by-Side Preview"], horizontal=True)
        show_vertices = st.checkbox("Show Vertex Points", value=True)
        show_bboxes = st.checkbox("Show Derived BBoxes", value=False)
        show_labels = st.checkbox("Show Object Labels", value=True)
        fill_opacity = st.slider("Polygon Fill Opacity", min_value=0.0, max_value=0.7, value=0.28, step=0.05)
        line_width = st.slider("Stroke Thickness", min_value=1, max_value=8, value=3)

        if dataset_name == "Cleaned_Training_Data":
            if st.button("🔄 Sync -> Cleaned_Polygon_VLM_Data", width="stretch"):
                summary = export_polygon_dataset(source_dir=dataset_dir)
                st.success(
                    f"Synced {summary['splits']['train']['images']} train + "
                    f"{summary['splits']['val']['images']} val samples."
                )

    filtered = []
    for item in all_items:
        if split_filter != "all" and item["split"] != split_filter:
            continue
        if class_filter is not None and class_filter not in item["class_ids"]:
            continue
        if shape_filter != "All shapes" and shape_filter not in item["shapes"]:
            continue
        if item["object_count"] < min_objects:
            continue
        if search_query and search_query not in item["id"].lower():
            continue
        status = reviews.get(item["key"], {}).get("status", "unreviewed")
        if review_filter == "Unreviewed" and status != "unreviewed":
            continue
        if review_filter == "Approved" and status != "approved":
            continue
        if review_filter == "Flagged" and status != "flagged":
            continue
        filtered.append(item)

    approved_total = sum(1 for item in all_items if reviews.get(item["key"], {}).get("status") == "approved")
    flagged_total = sum(1 for item in all_items if reviews.get(item["key"], {}).get("status") == "flagged")
    total_polys = sum(item["object_count"] for item in filtered)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(_metric_card("Matching Images", f"{len(filtered)} / {len(all_items)}"), unsafe_allow_html=True)
    k2.markdown(_metric_card("Polygons in Filter", str(total_polys)), unsafe_allow_html=True)
    k3.markdown(_metric_card("Approved (Dataset)", str(approved_total)), unsafe_allow_html=True)
    k4.markdown(_metric_card("Flagged (Dataset)", str(flagged_total)), unsafe_allow_html=True)

    if not filtered:
        st.info("No images match the current filter combination.")
        return

    if st.session_state.sample_idx >= len(filtered) or st.session_state.sample_idx < 0:
        st.session_state.sample_idx = 0

    nav1, nav2, nav3, nav4 = st.columns([1, 5, 1, 1.4])
    with nav1:
        if st.button("◀ Prev", width="stretch"):
            st.session_state.sample_idx = (st.session_state.sample_idx - 1) % len(filtered)
            st.rerun()
    with nav2:
        options = [f"{i + 1}/{len(filtered)} — [{it['split']}] {it['id']} ({it['object_count']} obj)" for i, it in enumerate(filtered)]
        chosen = st.selectbox(
            "Jump to Image",
            range(len(filtered)),
            index=st.session_state.sample_idx,
            format_func=lambda idx: options[idx],
            label_visibility="collapsed",
        )
        if chosen != st.session_state.sample_idx:
            st.session_state.sample_idx = chosen
            st.rerun()
    with nav3:
        if st.button("Next ▶", width="stretch"):
            st.session_state.sample_idx = (st.session_state.sample_idx + 1) % len(filtered)
            st.rerun()
    with nav4:
        if st.button("Next Unreviewed ⏭", width="stretch"):
            start = st.session_state.sample_idx
            for offset in range(1, len(filtered) + 1):
                cand_idx = (start + offset) % len(filtered)
                if reviews.get(filtered[cand_idx]["key"], {}).get("status", "unreviewed") == "unreviewed":
                    st.session_state.sample_idx = cand_idx
                    st.rerun()

    current = filtered[st.session_state.sample_idx]
    with Image.open(current["img_path"]) as im:
        orig_img = im.convert("RGB")
    img_w, img_h = orig_img.size
    objects = parse_yolo_polygon_file(current["lbl_path"], img_w, img_h, schema)

    cur_review = reviews.get(current["key"], {})
    cur_status = cur_review.get("status", "unreviewed")
    badge_cls = "badge-green" if cur_status == "approved" else ("badge-red" if cur_status == "flagged" else "badge-amber")

    st.markdown(
        f"**`{current['key']}`** · `{img_w}×{img_h}px` · `{len(objects)} polygons` · "
        f"<span class='badge {badge_cls}'>{cur_status.upper()}</span>",
        unsafe_allow_html=True,
    )
    if dataset_name == "Cleaned_Polygon_VLM_Data":
        st.caption("Tip: Edit master labels in `Cleaned_Training_Data` and click Sync if you want changes preserved on re-export.")

    col_img, col_info = st.columns([1.55, 1.0])
    with col_img:
        if view_mode == "Interactive Editor":
            editor_fn = _get_polygon_editor_component()
            image_uri, preview_w, preview_h = encode_image_data_uri(orig_img)
            editor_classes = [
                {
                    "id": int(cid),
                    "short": f"{info['shape_form']} | {info['alloy_grade']}",
                    "label": f"{cid}: {info['shape_form']} | {info['alloy_grade']}",
                }
                for cid, info in sorted(schema.items(), key=lambda kv: int(kv[0]))
            ]
            payload = {
                "imageUri": image_uri,
                "origW": img_w,
                "origH": img_h,
                "previewW": preview_w,
                "previewH": preview_h,
                "polygons": [{"class_id": o["class_id"], "polygon": o["polygon"]} for o in objects],
                "classes": editor_classes,
                "palette": {str(k): list(v) for k, v in CLASS_PALETTE.items()},
                "fillOpacity": fill_opacity,
                "lineWidth": line_width,
                "showLabels": show_labels,
                "showVertices": show_vertices,
                "showBBoxes": show_bboxes,
            }
            comp_res = editor_fn(
                data=payload,
                key=f"poly_ed_{dataset_name}_{current['key']}_{st.session_state.edit_rev}",
                on_saved_polygons_change=lambda: None,
            )
            saved_raw = getattr(comp_res, "saved_polygons", None)
            if saved_raw:
                try:
                    updated_polys = json.loads(saved_raw)
                    count_written = save_yolo_polygon_file(current["lbl_path"], updated_polys, img_w, img_h)
                    st.session_state.edit_rev += 1
                    st.toast(f"Saved {count_written} polygons to {current['lbl_path'].name}")
                    st.rerun()
                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    st.error(f"Could not save polygons: {exc}")

            # 1-click Bulk Cluster Merge tool directly below the canvas
            with st.expander("Bulk Region Helper (Auto-Merge Touching Same-Class Polygons)"):
                m_col1, m_col2 = st.columns([1.2, 1])
                gap_px = m_col1.slider("Merge Gap Tolerance (px)", min_value=0, max_value=60, value=12, step=2)
                if m_col2.button("Merge Touching -> Bulk & Save", width="stretch"):
                    merged_objs = merge_same_class_polygons(objects, img_w, img_h, schema, gap_px=gap_px)
                    count_written = save_yolo_polygon_file(current["lbl_path"], merged_objs, img_w, img_h)
                    st.session_state.edit_rev += 1
                    st.toast(f"Merged {len(objects)} -> {count_written} bulk polygons in {current['lbl_path'].name}")
                    st.rerun()

            if objects:
                with st.expander("Numeric Vertex Table Editor"):
                    sel_obj_idx = st.selectbox(
                        "Polygon to Edit",
                        range(len(objects)),
                        format_func=lambda i: f"#{objects[i]['index']} {objects[i]['shape']} ({objects[i]['num_vertices']} verts)",
                    )
                    target_obj = objects[sel_obj_idx]
                    df_pts = pd.DataFrame(target_obj["polygon"], columns=["x", "y"])
                    edited_df = st.data_editor(
                        df_pts,
                        num_rows="dynamic",
                        width="stretch",
                        key=f"tbl_{dataset_name}_{current['key']}_{sel_obj_idx}_{st.session_state.edit_rev}",
                    )
                    if st.button("Save Table Coordinates", width="stretch"):
                        clean_pts = [
                            [int(round(row["x"])), int(round(row["y"]))]
                            for _, row in edited_df.dropna().iterrows()
                        ]
                        if len(clean_pts) < 3:
                            st.error("A polygon must have at least 3 valid vertices.")
                        else:
                            updated_all = [{"class_id": o["class_id"], "polygon": o["polygon"]} for o in objects]
                            updated_all[sel_obj_idx]["polygon"] = clean_pts
                            save_yolo_polygon_file(current["lbl_path"], updated_all, img_w, img_h)
                            st.session_state.edit_rev += 1
                            st.toast(f"Updated polygon #{target_obj['index']} vertices")
                            st.rerun()
        else:
            iso_options = ["All Objects"] + [f"#{o['index']} {o['shape']} ({o['num_vertices']} verts)" for o in objects]
            iso_choice = st.selectbox("Highlight Object", range(len(iso_options)), format_func=lambda i: iso_options[i])
            highlight_idx = None if iso_choice == 0 else iso_choice
            rendered = render_annotated_image(
                orig_img,
                objects,
                show_polygons=True,
                show_vertices=show_vertices,
                show_bboxes=show_bboxes,
                show_labels=show_labels,
                fill_opacity=fill_opacity,
                line_width=line_width,
                highlight_index=highlight_idx,
            )
            c_raw, c_ann = st.columns(2)
            c_raw.image(orig_img, caption="Original Image", width="stretch")
            c_ann.image(rendered, caption="Polygon / AOI Overlay", width="stretch")

    with col_info:
        st.markdown("#### Label Validation")
        note_val = st.text_input(
            "Validation Note (optional)",
            value=cur_review.get("note", ""),
            placeholder="e.g. loose polygon, missing bar, wrong alloy class",
            key=f"note_{dataset_name}_{current['key']}",
        )
        b_ok, b_flag, b_clear = st.columns(3)
        now_iso = datetime.now(timezone.utc).isoformat()
        if b_ok.button("✓ Approve", type="primary", width="stretch"):
            reviews[current["key"]] = {"status": "approved", "note": note_val, "updated_at": now_iso}
            save_review_log(review_log_path, reviews)
            if st.session_state.sample_idx + 1 < len(filtered):
                st.session_state.sample_idx += 1
            st.rerun()
        if b_flag.button("⚑ Flag Issue", width="stretch"):
            reviews[current["key"]] = {"status": "flagged", "note": note_val, "updated_at": now_iso}
            save_review_log(review_log_path, reviews)
            st.rerun()
        if b_clear.button("Reset", width="stretch"):
            reviews.pop(current["key"], None)
            save_review_log(review_log_path, reviews)
            st.rerun()

        st.download_button(
            "Export Review Log (JSON)",
            data=json.dumps(reviews, indent=2),
            file_name=f"{dataset_name}_review_log.json",
            mime="application/json",
            width="stretch",
        )

        st.markdown("#### Annotated Objects")
        if objects:
            rows_html = "".join(
                f"<tr>"
                f"<td>#{o['index']}</td>"
                f"<td>{o['class_id']}</td>"
                f"<td>{html.escape(str(o['shape']))}</td>"
                f"<td>{html.escape(str(o['alloy_grade']))}</td>"
                f"<td>{o['num_vertices']}</td>"
                f"<td>{o['area_pct']:.1f}%</td>"
                f"</tr>"
                for o in objects
            )
            st.markdown(
                f"<table class='data-table'>"
                f"<thead><tr><th>#</th><th>CID</th><th>Shape</th><th>Alloy</th><th>Verts</th><th>Area</th></tr></thead>"
                f"<tbody>{rows_html}</tbody>"
                f"</table>",
                unsafe_allow_html=True,
            )
        else:
            st.warning("No valid annotations found in label file.")

        with st.expander("Raw YOLO Polygon Label (.txt)"):
            raw_txt = current["lbl_path"].read_text(encoding="utf-8") if current["lbl_path"].exists() else "<missing>"
            st.code(raw_txt, language="text")

        with st.expander("Pixel-Space Polygon JSON"):
            st.code(json.dumps(objects, indent=2), language="json")


if __name__ == "__main__":
    run_app()
