"""
consolidate_and_deduplicate.py
------------------------------
Copies all samples into a new clean folder (dataset/Cleaned_Training_Data)
without touching the existing dataset folders.
Detects and resolves:
1. Split leakage (identical sample appearing in both train and val).
2. Content duplicates (identical image bytes with duplicate filenames).
3. Conflicting duplicate annotations.
Generates an audit report: dataset/Cleaned_Training_Data/duplicates_audit.json
and a portable dataset.yaml.
"""

import os
import shutil
import hashlib
import json
from pathlib import Path
from collections import defaultdict


def hash_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run():
    base_dir = Path("dataset").resolve()
    src_dir = base_dir / "Training Data"
    dst_dir = base_dir / "Cleaned_Training_Data"

    print(f"Source: {src_dir}")
    print(f"Destination: {dst_dir}")

    # Ensure destination directory structure
    for split in ["train", "val"]:
        (dst_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 1. Collect all samples from source
    raw_samples = []
    for split in ["train", "val"]:
        img_folder = src_dir / "images" / split
        lbl_folder = src_dir / "labels" / split
        for img_file in sorted(img_folder.glob("*.jpg")):
            lbl_file = lbl_folder / f"{img_file.stem}.txt"
            raw_samples.append({
                "split": split,
                "img_path": img_file,
                "lbl_path": lbl_file if lbl_file.exists() else None,
                "stem": img_file.stem,
                "filename": img_file.name,
                "hash": hash_file(img_file)
            })

    print(f"Total raw samples found in source: {len(raw_samples)}")

    # 2. Group by visual content hash to detect duplicates
    by_hash = defaultdict(list)
    for s in raw_samples:
        by_hash[s["hash"]].append(s)

    audit_records = []
    clean_samples = []

    for h, group in by_hash.items():
        if len(group) == 1:
            clean_samples.append(group[0])
        else:
            # Duplicate detected!
            print(f"\n[!] Duplicate group detected for hash {h}:")
            for item in group:
                print(f"    - Split: {item['split']}, File: {item['filename']}")

            filenames = [x["filename"] for x in group]
            splits = [x["split"] for x in group]

            # Case A: Exact same filename across train and val (data leakage)
            if len(set(filenames)) == 1 and "train" in splits and "val" in splits:
                chosen = [x for x in group if x["split"] == "train"][0]
                removed = [x for x in group if x["split"] == "val"][0]
                action = "Removed duplicate from 'val' to prevent train-val data leakage. Kept in 'train'."
                clean_samples.append(chosen)
                audit_records.append({
                    "hash": h,
                    "reason": "Train-Val Data Leakage",
                    "action_taken": action,
                    "kept": {"split": chosen["split"], "file": chosen["filename"]},
                    "dropped": [{"split": removed["split"], "file": removed["filename"]}]
                })

            # Case B: Same class duplicate with different numbers (e.g. 15-5PH_7 vs 15-5PH_14)
            elif "Ferrous_Steel_Sheet_15-5PH_7.jpg" in filenames and "Ferrous_Steel_Sheet_15-5PH_14.jpg" in filenames:
                chosen = [x for x in group if x["filename"] == "Ferrous_Steel_Sheet_15-5PH_7.jpg"][0]
                removed = [x for x in group if x["filename"] == "Ferrous_Steel_Sheet_15-5PH_14.jpg"][0]
                action = "Identical image in train split for same class. Kept '..._7.jpg', dropped duplicate '..._14.jpg'."
                clean_samples.append(chosen)
                audit_records.append({
                    "hash": h,
                    "reason": "Identical Image Duplicate within same class",
                    "action_taken": action,
                    "kept": {"split": chosen["split"], "file": chosen["filename"]},
                    "dropped": [{"split": removed["split"], "file": removed["filename"]}]
                })

            # Case C: Conflicting class labels (Plate 7050 vs Sheet 2024)
            elif "NonFerrous_Aluminium_Plate_Aluminium7050_63.jpg" in filenames:
                # Keep Plate 7050 (has detailed 4-polygon segmentation annotations)
                chosen = [x for x in group if x["filename"] == "NonFerrous_Aluminium_Plate_Aluminium7050_63.jpg"][0]
                removed = [x for x in group if x["filename"] == "NonFerrous_Aluminium_Sheet_Aluminium2024_26.jpg"][0]
                action = "Identical image scraped into two different classes. Kept Plate 7050 (more detailed 4-part segmentation annotation), dropped Sheet 2024 duplicate."
                clean_samples.append(chosen)
                audit_records.append({
                    "hash": h,
                    "reason": "Cross-Class Duplicate Image Conflict",
                    "action_taken": action,
                    "kept": {"split": chosen["split"], "file": chosen["filename"]},
                    "dropped": [{"split": removed["split"], "file": removed["filename"]}]
                })
            else:
                # Fallback: keep first occurrence
                chosen = group[0]
                removed = group[1:]
                action = "Kept first occurrence, dropped subsequent duplicate copies."
                clean_samples.append(chosen)
                audit_records.append({
                    "hash": h,
                    "reason": "Duplicate Image Content",
                    "action_taken": action,
                    "kept": {"split": chosen["split"], "file": chosen["filename"]},
                    "dropped": [{"split": x["split"], "file": x["filename"]} for x in removed]
                })

    print(f"\nTotal clean unique samples retained: {len(clean_samples)}")

    # 3. Copy clean files to destination
    train_count = 0
    val_count = 0

    for s in clean_samples:
        split = s["split"]
        target_img = dst_dir / "images" / split / s["filename"]
        target_lbl = dst_dir / "labels" / split / s["lbl_path"].name

        shutil.copy2(s["img_path"], target_img)
        if s["lbl_path"] and s["lbl_path"].exists():
            shutil.copy2(s["lbl_path"], target_lbl)

        if split == "train":
            train_count += 1
        else:
            val_count += 1

    print(f"Copied {train_count} train samples and {val_count} val samples.")

    # 4. Generate Clean dataset.yaml
    yaml_text = f"""# Deduplicated and Cleaned Aircraft Scrap Dataset
path: {dst_dir.as_posix()}
train: images/train
val: images/val

nc: 9
names:
  0: NonMetallic_Composite_Sheet_CFRP
  1: NonFerrous_Nickel_HeavyRingForgings_Rene41
  2: NonFerrous_Titanium_Tube/pipe_Ti-6Al-4V (Grade 5)
  3: NonFerrous_Aluminium_Extrusion_Aluminium6061
  4: Ferrous_Steel_Rod/bar_300M
  5: Ferrous_Steel_Sheet_15-5PH
  6: NonFerrous_Aluminium_Sheet_Aluminium2024
  7: NonFerrous_Aluminium_Rod/bar_Aluminium7075
  8: NonFerrous_Aluminium_Plate_Aluminium7050
"""
    yaml_file = dst_dir / "dataset.yaml"
    with open(yaml_file, "w", encoding="utf-8") as f:
        f.write(yaml_text)

    # 5. Write audit report
    audit_file = dst_dir / "duplicates_audit.json"
    with open(audit_file, "w", encoding="utf-8") as f:
        json.dump({
            "total_raw_source_samples": len(raw_samples),
            "total_cleaned_samples": len(clean_samples),
            "total_duplicates_resolved": len(audit_records),
            "train_samples": train_count,
            "val_samples": val_count,
            "audit_details": audit_records
        }, f, indent=2)

    print(f"Generated clean dataset config: {yaml_file}")
    print(f"Generated audit log: {audit_file}")
    print("\n[SUCCESS] All samples copied and deduplicated without modifying existing folders.")


if __name__ == "__main__":
    run()
