"""
vlm_loader.py
-------------
PyTorch Dataset that loads directly from dataset/Cleaned_Training_Data
and dimensions_schema.json on the fly.
Aligns target bounding boxes to Qwen2.5-VL's smart-resized coordinate space
[xmin, ymin, xmax, ymax] and provides coordinate rescaling helpers.
"""

import json
import math
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_MIN_PIXELS = 256 * 28 * 28
# 640*28*28 raises resolution +25% over 512*28*28 while staying below the ~18GB unified-RAM paging cliff on 16GB XPU
DEFAULT_MAX_PIXELS = 640 * 28 * 28
# Polygon JSON targets use longer token sequences on dense scenes, so 512*28*28 keeps 16GB XPU peak memory safe
DEFAULT_POLYGON_MAX_PIXELS = 512 * 28 * 28
DEFAULT_VLM_PROMPT = (
    "You are an aerospace scrap recycling inspection AI. Detect all scrap components in this image. "
    "Return a JSON array of objects, each with bbox_2d [xmin, ymin, xmax, ymax], "
    "shape, nature, base_material, alloy_grade, and magnetic status."
)
DEFAULT_POLYGON_VLM_PROMPT = (
    "You are an aerospace scrap recycling inspection AI. Detect all scrap components in this image. "
    "Return a JSON array of objects, each with polygon [[x,y],...] outlining the component, "
    "shape, nature, base_material, alloy_grade, and magnetic status."
)


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """
    Compute Qwen2.5-VL resized (height, width) preserving aspect ratio
    while keeping dimensions divisible by `factor` and pixel count in [min_pixels, max_pixels].
    """
    if min(height, width) <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({height}, {width})")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"Absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return h_bar, w_bar


def rescale_bbox(
    bbox: list[float] | tuple[float, ...],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> list[int]:
    """Rescale [xmin, ymin, xmax, ymax] from src_size (w, h) to dst_size (w, h)."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError(f"Sizes must be positive, got src={src_size}, dst={dst_size}")

    x1, y1, x2, y2 = bbox
    sx = dst_w / src_w
    sy = dst_h / src_h
    return [
        max(0, min(dst_w, int(round(x1 * sx)))),
        max(0, min(dst_h, int(round(y1 * sy)))),
        max(0, min(dst_w, int(round(x2 * sx)))),
        max(0, min(dst_h, int(round(y2 * sy)))),
    ]


def rescale_polygon(
    polygon: list[list[float]] | list[tuple[float, float]],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> list[list[int]]:
    """Rescale polygon [[x, y], ...] from src_size (w, h) to dst_size (w, h)."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError(f"Sizes must be positive, got src={src_size}, dst={dst_size}")

    sx = dst_w / src_w
    sy = dst_h / src_h
    return [
        [
            max(0, min(dst_w, int(round(pt[0] * sx)))),
            max(0, min(dst_h, int(round(pt[1] * sy)))),
        ]
        for pt in polygon
    ]


def dedupe_polygon_ring(points: list[list[int]]) -> list[list[int]]:
    """Remove consecutive duplicate points and redundant closing vertices while preserving >=3 points."""
    cleaned = []
    for pt in points:
        if not cleaned or pt != cleaned[-1]:
            cleaned.append(pt)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned if len(cleaned) >= 3 else points[:3]


def simplify_polygon(points: list[list[int]], max_vertices: int | None = None) -> list[list[int]]:
    """Simplify a closed polygon to at most `max_vertices` via Visvalingam-Whyatt area pruning."""
    pts = list(dedupe_polygon_ring(points))
    if max_vertices is None or len(pts) <= max_vertices:
        return pts

    target = max(3, max_vertices)
    while len(pts) > target:
        n = len(pts)
        min_area = float("inf")
        min_idx = 0
        for i in range(n):
            a = pts[(i - 1) % n]
            b = pts[i]
            c = pts[(i + 1) % n]
            area = abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
            if area < min_area:
                min_area = area
                min_idx = i
        pts.pop(min_idx)
    return pts


def polygon_to_bbox(polygon: list[list[int]] | list[tuple[int, int]]) -> list[int]:
    """Compute tight [xmin, ymin, xmax, ymax] bounding box from a polygon."""
    xs = [int(round(pt[0])) for pt in polygon]
    ys = [int(round(pt[1])) for pt in polygon]
    return [min(xs), min(ys), max(xs), max(ys)]


class CleanedScrapVLMDataset(Dataset):
    """
    Directly streams image-label pairs from dataset/Cleaned_Training_Data.
    Dynamically converts YOLO polygon annotations into Qwen2.5-VL [xmin, ymin, xmax, ymax]
    bounding boxes (or simplified polygon outlines when `include_polygons=True`) aligned to
    the smart-resized image coordinate space and multi-dimensional metadata.
    """

    def __init__(
        self,
        data_dir: str | Path = "dataset/Cleaned_Training_Data",
        schema_path: str | Path = "dataset/dimensions_schema.json",
        split: str = "train",
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        resize_to_model_space: bool = True,
        prompt: str = DEFAULT_VLM_PROMPT,
        include_polygons: bool = False,
        max_vertices_per_polygon: int | None = 12,
        max_total_vertices: int | None = 110,
    ):
        self.data_dir = Path(data_dir).resolve()
        self.img_dir = self.data_dir / "images" / split
        self.lbl_dir = self.data_dir / "labels" / split
        self.split = split
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.resize_to_model_space = resize_to_model_space
        self.prompt = prompt
        self.include_polygons = include_polygons
        self.max_vertices_per_polygon = max_vertices_per_polygon
        self.max_total_vertices = max_total_vertices

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.img_dir}")
        if not self.lbl_dir.exists():
            raise FileNotFoundError(f"Label directory not found: {self.lbl_dir}")

        with open(schema_path, "r", encoding="utf-8") as f:
            self.schema = json.load(f)["classes"]

        self.samples = []
        img_files = sorted(
            (p for p in self.img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name,
        )
        for img_path in img_files:
            lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                self.samples.append((img_path, lbl_path))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, lbl_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size

        if self.resize_to_model_space:
            resized_h, resized_w = smart_resize(
                orig_h,
                orig_w,
                factor=28,
                min_pixels=self.min_pixels,
                max_pixels=self.max_pixels,
            )
            target_w, target_h = resized_w, resized_h
        else:
            target_w, target_h = orig_w, orig_h

        raw_records = []
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = parts[0]
                coords = [float(x) for x in parts[1:]]
                if len(coords) < 4 or len(coords) % 2 != 0:
                    continue

                xs = coords[0::2]
                ys = coords[1::2]
                if self.include_polygons and len(coords) >= 6:
                    pts = dedupe_polygon_ring([
                        [
                            max(0, min(target_w, int(round(min(1.0, max(0.0, xs[i])) * target_w)))),
                            max(0, min(target_h, int(round(min(1.0, max(0.0, ys[i])) * target_h)))),
                        ]
                        for i in range(len(xs))
                    ])
                    raw_records.append((cid, pts, polygon_to_bbox(pts)))
                else:
                    xmin = max(0, min(target_w, int(round(max(0.0, min(xs)) * target_w))))
                    xmax = max(0, min(target_w, int(round(min(1.0, max(xs)) * target_w))))
                    ymin = max(0, min(target_h, int(round(max(0.0, min(ys)) * target_h))))
                    ymax = max(0, min(target_h, int(round(min(1.0, max(ys)) * target_h))))
                    raw_records.append((cid, None, [xmin, ymin, xmax, ymax]))

        per_poly_cap = self.max_vertices_per_polygon
        if self.include_polygons and self.max_total_vertices and raw_records:
            poly_records = [pts for _, pts, _ in raw_records if pts is not None]
            if poly_records:
                est_total = sum(min(len(p), per_poly_cap) if per_poly_cap else len(p) for p in poly_records)
                if est_total > self.max_total_vertices:
                    per_poly_cap = max(4, self.max_total_vertices // len(poly_records))

        objects = []
        for cid, pts, bbox in raw_records:
            meta = self.schema.get(cid, {})
            if self.include_polygons and pts is not None:
                simp_pts = simplify_polygon(pts, max_vertices=per_poly_cap)
                obj = {"polygon": simp_pts}
                sort_box = polygon_to_bbox(simp_pts)
            else:
                obj = {"bbox_2d": bbox}
                sort_box = bbox
            obj.update({
                "shape": meta.get("shape_form"),
                "nature": meta.get("nature"),
                "base_material": meta.get("base_material"),
                "alloy_grade": meta.get("alloy_grade"),
                "magnetic": meta.get("magnetic"),
            })
            objects.append((sort_box, obj))

        # Sort top-to-bottom, left-to-right so autoregressive generation has a deterministic scan order
        objects.sort(key=lambda pair: (pair[0][1], pair[0][0], pair[0][3], pair[0][2]))
        objects = [pair[1] for pair in objects]
        target_json = json.dumps(objects, separators=(",", ":"))
        image_part = {"type": "image", "image": image}
        if self.resize_to_model_space:
            image_part["min_pixels"] = self.min_pixels
            image_part["max_pixels"] = self.max_pixels
        messages = [
            {
                "role": "user",
                "content": [
                    image_part,
                    {"type": "text", "text": self.prompt},
                ],
            },
            {
                "role": "assistant",
                "content": target_json,
            },
        ]

        return {
            "image": image,
            "image_path": str(img_path),
            "id": img_path.stem,
            "orig_size": (orig_w, orig_h),
            "resized_size": (target_w, target_h),
            "prompt": self.prompt,
            "messages": messages,
            "target_json": target_json,
            "objects": objects,
        }


class CleanedScrapPolygonVLMDataset(CleanedScrapVLMDataset):
    """Convenience dataset yielding simplified polygon outlines [[x, y], ...] instead of rectangles."""

    def __init__(
        self,
        data_dir: str | Path = "dataset/Cleaned_Training_Data",
        schema_path: str | Path = "dataset/dimensions_schema.json",
        split: str = "train",
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_POLYGON_MAX_PIXELS,
        resize_to_model_space: bool = True,
        prompt: str = DEFAULT_POLYGON_VLM_PROMPT,
        max_vertices_per_polygon: int | None = 12,
        max_total_vertices: int | None = 110,
    ):
        super().__init__(
            data_dir=data_dir,
            schema_path=schema_path,
            split=split,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            resize_to_model_space=resize_to_model_space,
            prompt=prompt,
            include_polygons=True,
            max_vertices_per_polygon=max_vertices_per_polygon,
            max_total_vertices=max_total_vertices,
        )


if __name__ == "__main__":
    train_ds = CleanedScrapVLMDataset(split="train")
    val_ds = CleanedScrapVLMDataset(split="val")
    print(f"Directly loaded Train samples: {len(train_ds)}")
    print(f"Directly loaded Val samples: {len(val_ds)}")

    sample = train_ds[0]
    print("\n--- On-The-Fly Loaded Sample 0 ---")
    print("ID:", sample["id"])
    print("Original size:", sample["orig_size"], "-> Model space size:", sample["resized_size"])
    print("Target JSON:")
    print(sample["target_json"])
