"""
remap_dataset.py
----------------
Utility to generate dimension-specific YOLO segmentation datasets from the master dataset.

Usage:
    # See available dimensions
    python dataset/remap_dataset.py --list-dimensions

    # Preview distribution for a dimension
    python dataset/remap_dataset.py --dimension shape_form --dry-run

    # Generate a new dataset folder and dataset.yaml for 'shape_form'
    python dataset/remap_dataset.py --dimension shape_form --output-dir "dataset/Training_Data_Shape"

    # Generate for 'nature' (Ferrous vs Non-Ferrous)
    python dataset/remap_dataset.py --dimension nature --output-dir "dataset/Training_Data_Nature"
"""

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DEFAULT_SOURCE_DIR = Path(__file__).resolve().parent / "Cleaned_Training_Data"
DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "dimensions_schema.json"


def load_schema(schema_path: str | Path) -> dict:
    with open(schema_path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_available_dimensions(schema: dict) -> list[str]:
    dims = set()
    for c_data in schema["classes"].values():
        dims.update(c_data.keys())
    dims.discard("raw_name")
    return sorted(dims)


def _find_image_for_stem(image_dir: Path, stem: str) -> Path | None:
    if not image_dir.exists():
        return None
    for ext in IMAGE_EXTENSIONS:
        for candidate_ext in (ext, ext.upper()):
            candidate = image_dir / f"{stem}{candidate_ext}"
            if candidate.exists():
                return candidate
    return None


def remap_dataset(
    source_dir: str | Path,
    schema_path: str | Path,
    dimension: str,
    output_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict:
    if not dry_run and not output_dir:
        raise ValueError("Provide --output-dir when not running with --dry-run.")

    source_path = Path(source_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"Source dataset directory not found: {source_path}")

    schema = load_schema(schema_path)
    classes_info = schema["classes"]
    available_dims = list_available_dimensions(schema)

    if dimension not in available_dims:
        raise ValueError(f"Dimension '{dimension}' not found. Available dimensions: {available_dims}")

    # Build unique mapping for the target dimension
    dim_values = sorted({str(c_data[dimension]) for c_data in classes_info.values()})
    val_to_new_id = {val: idx for idx, val in enumerate(dim_values)}
    old_id_to_new_id = {int(k): val_to_new_id[str(v[dimension])] for k, v in classes_info.items()}

    print("\n=======================================================")
    print(f"Remapping dataset to dimension: '{dimension}'")
    print(f"New Class Mapping (nc={len(dim_values)}):")
    for val, idx in val_to_new_id.items():
        original_cids = [k for k, v in classes_info.items() if str(v[dimension]) == val]
        print(f"  [{idx}] {val} <- Classes {original_cids}")
    print("=======================================================\n")

    splits = ["train", "val"]
    stats = {"dimension": dimension, "names": dim_values, "splits": {}}

    for split in splits:
        label_dir = source_path / "labels" / split
        image_dir = source_path / "images" / split

        if not label_dir.exists():
            continue

        label_files = sorted(label_dir.glob("*.txt"))
        new_counts = Counter()

        if not dry_run and output_dir:
            out_label_dir = Path(output_dir) / "labels" / split
            out_img_dir = Path(output_dir) / "images" / split
            out_label_dir.mkdir(parents=True, exist_ok=True)
            out_img_dir.mkdir(parents=True, exist_ok=True)

        for l_file in label_files:
            new_lines = []
            with open(l_file, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    old_cid = int(parts[0])
                    new_cid = old_id_to_new_id[old_cid]
                    new_counts[new_cid] += 1
                    new_lines.append(f"{new_cid} " + " ".join(parts[1:]))

            if not dry_run and output_dir:
                out_l_file = out_label_dir / l_file.name
                out_l_file.write_text(("\n".join(new_lines) + "\n") if new_lines else "", encoding="utf-8")

                src_img = _find_image_for_stem(image_dir, l_file.stem)
                if src_img is not None:
                    dst_img = out_img_dir / src_img.name
                    if not dst_img.exists():
                        try:
                            os.link(src_img, dst_img)
                        except OSError:
                            shutil.copy2(src_img, dst_img)

        stats["splits"][split] = {"total_images": len(label_files), "instances": dict(new_counts)}

    print("Summary of instance counts:")
    for split, data in stats["splits"].items():
        print(f" Split '{split}' ({data['total_images']} images):")
        for cid, count in sorted(data["instances"].items()):
            print(f"   Class {cid} ({dim_values[cid]}): {count} instances")

    if not dry_run and output_dir:
        yaml_lines = [
            f"# Auto-generated by remap_dataset.py for dimension: {dimension}",
            "path: .",
            "train: images/train",
            "val: images/val",
            "",
            f"nc: {len(dim_values)}",
            "names:",
        ]
        for idx, val in enumerate(dim_values):
            yaml_lines.append(f"  {idx}: {val}")

        yaml_path = Path(output_dir) / "dataset.yaml"
        yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        stats["yaml_path"] = str(yaml_path.resolve())
        print(f"\nCreated dataset config: {yaml_path}")
        print(f"Done! Ready to train with: yolo segment train data=\"{yaml_path.resolve().as_posix()}\"")

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Remap YOLO segmentation dataset to multi-dimensional attributes.")
    parser.add_argument(
        "--source-dir",
        default=str(DEFAULT_SOURCE_DIR),
        help="Path to source YOLO dataset root (default: dataset/Cleaned_Training_Data)",
    )
    parser.add_argument(
        "--schema",
        default=str(DEFAULT_SCHEMA_PATH),
        help="Path to dimensions_schema.json",
    )
    parser.add_argument("--dimension", help="Target dimension to project classes to")
    parser.add_argument("--output-dir", help="Output path for the new remapped dataset")
    parser.add_argument("--dry-run", action="store_true", help="Only preview the transformation without writing files")
    parser.add_argument("--list-dimensions", action="store_true", help="List all available dimensions")

    args = parser.parse_args()

    if args.list_dimensions:
        schema = load_schema(args.schema)
        print("\nAvailable Dimensions:")
        for d in list_available_dimensions(schema):
            unique_vals = sorted({str(c[d]) for c in schema["classes"].values()})
            print(f"  - {d:24s} -> {len(unique_vals)} unique values: {unique_vals}")
        sys.exit(0)

    if not args.dimension:
        print("Please provide a --dimension, or use --list-dimensions.", file=sys.stderr)
        sys.exit(1)

    try:
        remap_dataset(
            source_dir=args.source_dir,
            schema_path=args.schema,
            dimension=args.dimension,
            output_dir=args.output_dir,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
