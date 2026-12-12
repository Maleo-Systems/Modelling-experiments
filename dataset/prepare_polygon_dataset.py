"""
prepare_polygon_dataset.py
--------------------------
Exports a standalone, inspectable polygon dataset folder
(default: dataset/Cleaned_Polygon_VLM_Data) from dataset/Cleaned_Training_Data.

Produces:
- images/{train,val}/        (hardlinked or copied from Cleaned_Training_Data)
- labels/{train,val}/        (cleaned & RDP-simplified normalized YOLO polygon .txt files)
- annotations/{train,val}.jsonl (VLM-ready polygon JSON records in smart_resize space)
- dataset.yaml               (portable YOLO dataset config)
- polygon_dataset_summary.json
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.eval_utils import compute_polygon_iou
from dataset.vlm_loader import (
    DEFAULT_MIN_PIXELS,
    DEFAULT_POLYGON_MAX_PIXELS,
    IMAGE_EXTENSIONS,
    dedupe_polygon_ring,
    polygon_to_bbox,
    simplify_polygon,
    smart_resize,
)

DEFAULT_SOURCE_DIR = REPO_ROOT / "dataset" / "Cleaned_Training_Data"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "dataset" / "Cleaned_Polygon_VLM_Data"
DEFAULT_SCHEMA_PATH = REPO_ROOT / "dataset" / "dimensions_schema.json"


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_polygon_dataset(
    source_dir: str | Path = DEFAULT_SOURCE_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    schema_path: str | Path = DEFAULT_SCHEMA_PATH,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_POLYGON_MAX_PIXELS,
    max_vertices_per_polygon: int | None = 12,
    max_total_vertices: int | None = 110,
) -> dict:
    """Export cleaned YOLO polygon labels and JSONL VLM records into a separate folder."""
    src_dir = Path(source_dir).resolve()
    dst_dir = Path(output_dir).resolve()
    schema_file = Path(schema_path).resolve()

    if not src_dir.exists():
        raise FileNotFoundError(f"Source dataset not found: {src_dir}")
    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_file}")

    schema = json.loads(schema_file.read_text(encoding="utf-8"))["classes"]
    (dst_dir / "annotations").mkdir(parents=True, exist_ok=True)

    summary_splits = {}
    simplification_ious = []

    for split in ("train", "val"):
        src_img_dir = src_dir / "images" / split
        src_lbl_dir = src_dir / "labels" / split
        if not src_img_dir.exists():
            continue

        dst_img_dir = dst_dir / "images" / split
        dst_lbl_dir = dst_dir / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_files = sorted(
            (p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name,
        )

        split_images = 0
        split_objects = 0
        raw_vertex_total = 0
        clean_vertex_total = 0
        jsonl_lines = []

        for img_path in img_files:
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            _link_or_copy(img_path, dst_img_dir / img_path.name)
            with Image.open(img_path) as im:
                orig_w, orig_h = im.size

            resized_h, resized_w = smart_resize(
                orig_h,
                orig_w,
                factor=28,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )

            raw_polys = []
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 7:
                    continue
                cid = parts[0]
                coords = [float(v) for v in parts[1:]]
                if len(coords) < 6 or len(coords) % 2 != 0:
                    continue
                pts = dedupe_polygon_ring([
                    [
                        max(0, min(resized_w, int(round(min(1.0, max(0.0, coords[i])) * resized_w)))),
                        max(0, min(resized_h, int(round(min(1.0, max(0.0, coords[i + 1])) * resized_h)))),
                    ]
                    for i in range(0, len(coords), 2)
                ])
                raw_polys.append((cid, pts))

            per_poly_cap = max_vertices_per_polygon
            if max_total_vertices and raw_polys:
                est_total = sum(min(len(pts), per_poly_cap) if per_poly_cap else len(pts) for _, pts in raw_polys)
                if est_total > max_total_vertices:
                    per_poly_cap = max(4, max_total_vertices // len(raw_polys))

            yolo_lines = []
            objects = []
            for cid, raw_pts in raw_polys:
                simp_pts = simplify_polygon(raw_pts, max_vertices=per_poly_cap)
                raw_vertex_total += len(raw_pts)
                clean_vertex_total += len(simp_pts)
                if len(simp_pts) < len(raw_pts):
                    simplification_ious.append(compute_polygon_iou(raw_pts, simp_pts))

                norm_tokens = [f"{pt[0] / resized_w:.6f} {pt[1] / resized_h:.6f}" for pt in simp_pts]
                yolo_lines.append(f"{cid} " + " ".join(norm_tokens))

                meta = schema.get(cid, {})
                objects.append((
                    polygon_to_bbox(simp_pts),
                    {
                        "polygon": simp_pts,
                        "shape": meta.get("shape_form"),
                        "nature": meta.get("nature"),
                        "base_material": meta.get("base_material"),
                        "alloy_grade": meta.get("alloy_grade"),
                        "magnetic": meta.get("magnetic"),
                    },
                ))

            objects.sort(key=lambda pair: (pair[0][1], pair[0][0], pair[0][3], pair[0][2]))
            ordered_objs = [pair[1] for pair in objects]

            (dst_lbl_dir / lbl_path.name).write_text(
                ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                encoding="utf-8",
            )

            jsonl_lines.append(
                json.dumps(
                    {
                        "id": img_path.stem,
                        "split": split,
                        "image": f"images/{split}/{img_path.name}",
                        "orig_size": [orig_w, orig_h],
                        "resized_size": [resized_w, resized_h],
                        "objects": ordered_objs,
                        "target_json": json.dumps(ordered_objs, separators=(",", ":")),
                    },
                    separators=(",", ":"),
                )
            )
            split_images += 1
            split_objects += len(ordered_objs)

        (dst_dir / "annotations" / f"{split}.jsonl").write_text(
            ("\n".join(jsonl_lines) + "\n") if jsonl_lines else "",
            encoding="utf-8",
        )
        summary_splits[split] = {
            "images": split_images,
            "objects": split_objects,
            "raw_vertices": raw_vertex_total,
            "cleaned_vertices": clean_vertex_total,
        }

    sorted_classes = sorted(schema.items(), key=lambda kv: int(kv[0]))
    yaml_lines = [
        "# Cleaned & Simplified Polygon Aircraft Scrap Dataset",
        "path: .",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(sorted_classes)}",
        "names:",
    ]
    for cid, info in sorted_classes:
        yaml_lines.append(f"  {cid}: {info['raw_name']}")
    (dst_dir / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    summary = {
        "source_dir": str(src_dir),
        "output_dir": str(dst_dir),
        "min_pixels": min_pixels,
        "max_pixels": max_pixels,
        "max_vertices_per_polygon": max_vertices_per_polygon,
        "max_total_vertices": max_total_vertices,
        "simplified_polygons_count": len(simplification_ious),
        "mean_simplification_iou": round(sum(simplification_ious) / len(simplification_ious), 4)
        if simplification_ious
        else 1.0,
        "min_simplification_iou": round(min(simplification_ious), 4) if simplification_ious else 1.0,
        "splits": summary_splits,
    }
    (dst_dir / "polygon_dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export separate cleaned polygon dataset folder.")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA_PATH))
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_POLYGON_MAX_PIXELS)
    parser.add_argument("--max-vertices", type=int, default=12)
    parser.add_argument("--max-total-vertices", type=int, default=110)
    args = parser.parse_args()

    result = export_polygon_dataset(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        schema_path=args.schema,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        max_vertices_per_polygon=args.max_vertices,
        max_total_vertices=args.max_total_vertices,
    )
    print(json.dumps(result, indent=2))
