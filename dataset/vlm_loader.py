"""
vlm_loader.py
-------------
PyTorch Dataset that loads directly from dataset/Cleaned_Training_Data
and dimensions_schema.json on-the-fly.
Does NOT require any intermediate JSON files or temporary folders.
"""

import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


class CleanedScrapVLMDataset(Dataset):
    """
    Directly streams image-label pairs from dataset/Cleaned_Training_Data.
    Dynamically converts YOLO polygon annotations into bounding boxes and
    multi-dimensional metadata attributes (shape, nature, alloy, etc.) on the fly.
    """
    def __init__(self, data_dir="dataset/Cleaned_Training_Data", schema_path="dataset/dimensions_schema.json", split="train"):
        self.data_dir = Path(data_dir).resolve()
        self.img_dir = self.data_dir / "images" / split
        self.lbl_dir = self.data_dir / "labels" / split
        self.split = split

        # Load dimensional metadata taxonomy
        with open(schema_path, "r", encoding="utf-8") as f:
            self.schema = json.load(f)["classes"]

        # Collect paired files
        self.samples = []
        for img_path in sorted(self.img_dir.glob("*.jpg")):
            lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                self.samples.append((img_path, lbl_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, lbl_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        # Parse polygon lines & extract bounding boxes + multi-dim attributes
        objects = []
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cid = parts[0]
                coords = [float(x) for x in parts[1:]]

                # Convert normalized polygon coordinates to pixel bounding box [ymin, xmin, ymax, xmax]
                xs = coords[0::2]
                ys = coords[1::2]
                xmin = max(0.0, min(xs)) * w
                xmax = min(1.0, max(xs)) * w
                ymin = max(0.0, min(ys)) * h
                ymax = min(1.0, max(ys)) * h

                meta = self.schema.get(cid, {})
                objects.append({
                    "bbox_2d": [round(ymin, 1), round(xmin, 1), round(ymax, 1), round(xmax, 1)],
                    "shape": meta.get("shape_form"),
                    "nature": meta.get("nature"),
                    "base_material": meta.get("base_material"),
                    "alloy_grade": meta.get("alloy_grade"),
                    "magnetic": meta.get("magnetic")
                })

        prompt = (
            "Detect and segment all aircraft scrap components in this image. "
            "Return a JSON array of objects with bounding box [ymin, xmin, ymax, xmax], "
            "shape, nature, base_material, alloy_grade, and magnetic status."
        )

        return {
            "image": image,
            "image_path": str(img_path),
            "id": img_path.stem,
            "prompt": prompt,
            "target_json": json.dumps(objects, indent=2),
            "objects": objects
        }


if __name__ == "__main__":
    train_ds = CleanedScrapVLMDataset(split="train")
    val_ds = CleanedScrapVLMDataset(split="val")
    print(f"Directly loaded Train samples: {len(train_ds)}")
    print(f"Directly loaded Val samples: {len(val_ds)}")

    sample = train_ds[0]
    print("\n--- On-The-Fly Loaded Sample 0 ---")
    print("ID:", sample["id"])
    print("Image size:", sample["image"].size)
    print("Target JSON:")
    print(sample["target_json"])
