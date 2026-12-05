"""
consolidate_and_deduplicate.py
------------------------------
Copies unique samples from a raw YOLO dataset into a clean folder
(default: dataset/Cleaned_Training_Data) without modifying the source folder.

Detects and resolves:
1. Split leakage (identical image appearing in both train and val).
2. Content duplicates (identical image bytes within the same class/split).
3. Cross-class conflicting duplicate images (keeps the richer annotation).

Generates an audit report (duplicates_audit.json) and a portable dataset.yaml.
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent


def hash_file(path: Path) -> str:
    """Return the MD5 hex digest of a file."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _count_annotations(lbl_path: Path | None) -> int:
    if not lbl_path or not lbl_path.exists():
        return 0
    with open(lbl_path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _label_classes(lbl_path: Path | None) -> set[str]:
    if not lbl_path or not lbl_path.exists():
        return set()
    classes = set()
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                classes.add(parts[0])
    return classes


def _natural_sort_key(filename: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", filename)]


def _choose_preferred_sample(candidates: list[dict]) -> dict:
    """Pick the best candidate by annotation count (desc), then natural filename order."""
    return min(
        candidates,
        key=lambda item: (-_count_annotations(item["lbl_path"]), _natural_sort_key(item["filename"])),
    )


def _load_class_names(schema_path: Path) -> dict[int, str]:
    with open(schema_path, "r", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    return {int(cid): info["raw_name"] for cid, info in sorted(classes.items(), key=lambda kv: int(kv[0]))}


def run(
    source_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    schema_path: str | Path | None = None,
) -> dict:
    src_dir = Path(source_dir).resolve() if source_dir else (DEFAULT_DATASET_DIR / "Training Data")
    dst_dir = Path(output_dir).resolve() if output_dir else (DEFAULT_DATASET_DIR / "Cleaned_Training_Data")
    schema_file = Path(schema_path).resolve() if schema_path else (DEFAULT_DATASET_DIR / "dimensions_schema.json")

    if not src_dir.exists():
        raise FileNotFoundError(
            f"Source dataset directory not found: {src_dir}. "
            "Pass --source-dir pointing to the raw YOLO dataset before running deduplication."
        )
    if not schema_file.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_file}")

    print(f"Source: {src_dir}")
    print(f"Destination: {dst_dir}")

    # 1. Collect all samples from source before touching destination
    raw_samples = []
    for split in ["train", "val"]:
        img_folder = src_dir / "images" / split
        lbl_folder = src_dir / "labels" / split
        if not img_folder.exists():
            continue
        img_files = sorted(
            (p for p in img_folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name,
        )
        for img_file in img_files:
            lbl_file = lbl_folder / f"{img_file.stem}.txt"
            raw_samples.append({
                "split": split,
                "img_path": img_file,
                "lbl_path": lbl_file if lbl_file.exists() else None,
                "stem": img_file.stem,
                "filename": img_file.name,
                "hash": hash_file(img_file),
            })

    if not raw_samples:
        raise ValueError(f"No image samples found under {src_dir / 'images'}. Aborting without overwriting {dst_dir}.")

    print(f"Total raw samples found in source: {len(raw_samples)}")

    # Ensure destination directory structure
    for split in ["train", "val"]:
        (dst_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 2. Group by visual content hash to detect duplicates
    by_hash = defaultdict(list)
    for s in raw_samples:
        by_hash[s["hash"]].append(s)

    audit_records = []
    clean_samples = []

    for h, group in by_hash.items():
        if len(group) == 1:
            clean_samples.append(group[0])
            continue

        print(f"\n[!] Duplicate group detected for hash {h}:")
        for item in group:
            print(f"    - Split: {item['split']}, File: {item['filename']}")

        splits = {x["split"] for x in group}
        class_sets = [_label_classes(x["lbl_path"]) for x in group]
        all_classes = set().union(*class_sets)

        if "train" in splits and "val" in splits:
            train_candidates = [x for x in group if x["split"] == "train"]
            chosen = _choose_preferred_sample(train_candidates)
            reason = "Train-Val Data Leakage"
            action = "Removed duplicate from 'val' to prevent train-val data leakage. Kept in 'train'."
        elif len(all_classes) > 1:
            chosen = _choose_preferred_sample(group)
            reason = "Cross-Class Duplicate Image Conflict"
            action = (
                f"Identical image appeared across conflicting classes ({sorted(all_classes)}). "
                f"Kept '{chosen['filename']}' ({_count_annotations(chosen['lbl_path'])} annotations)."
            )
        else:
            chosen = _choose_preferred_sample(group)
            reason = "Identical Image Duplicate within same class"
            action = f"Identical image duplicate in '{chosen['split']}'. Kept '{chosen['filename']}'."

        removed = [x for x in group if x is not chosen]
        clean_samples.append(chosen)
        audit_records.append({
            "hash": h,
            "reason": reason,
            "action_taken": action,
            "kept": {"split": chosen["split"], "file": chosen["filename"]},
            "dropped": [{"split": x["split"], "file": x["filename"]} for x in removed],
        })

    print(f"\nTotal clean unique samples retained: {len(clean_samples)}")

    # 3. Copy clean files to destination
    train_count = 0
    val_count = 0

    for s in clean_samples:
        split = s["split"]
        target_img = dst_dir / "images" / split / s["filename"]
        shutil.copy2(s["img_path"], target_img)

        if s["lbl_path"] and s["lbl_path"].exists():
            target_lbl = dst_dir / "labels" / split / s["lbl_path"].name
            shutil.copy2(s["lbl_path"], target_lbl)

        if split == "train":
            train_count += 1
        else:
            val_count += 1

    print(f"Copied {train_count} train samples and {val_count} val samples.")

    # 4. Generate portable dataset.yaml from schema
    class_names = _load_class_names(schema_file)
    yaml_lines = [
        "# Deduplicated and Cleaned Aircraft Scrap Dataset",
        "path: .",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for cid, name in class_names.items():
        yaml_lines.append(f"  {cid}: {name}")

    yaml_file = dst_dir / "dataset.yaml"
    yaml_file.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # 5. Write audit report
    summary = {
        "total_raw_source_samples": len(raw_samples),
        "total_cleaned_samples": len(clean_samples),
        "total_duplicates_resolved": len(audit_records),
        "train_samples": train_count,
        "val_samples": val_count,
        "audit_details": audit_records,
    }
    audit_file = dst_dir / "duplicates_audit.json"
    with open(audit_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Generated clean dataset config: {yaml_file}")
    print(f"Generated audit log: {audit_file}")
    print("\n[SUCCESS] All samples copied and deduplicated without modifying existing folders.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Consolidate and deduplicate YOLO dataset splits.")
    parser.add_argument("--source-dir", help="Path to raw YOLO dataset root (default: dataset/Training Data)")
    parser.add_argument("--output-dir", help="Destination path (default: dataset/Cleaned_Training_Data)")
    parser.add_argument("--schema", help="Path to dimensions_schema.json")
    args = parser.parse_args()

    try:
        run(source_dir=args.source_dir, output_dir=args.output_dir, schema_path=args.schema)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
