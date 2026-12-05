"""
train_yolo_seg.py
-----------------
Train an Ultralytics YOLO segmentation baseline on Cleaned_Training_Data
(9-class master dataset) or on any dimension-remapped projection via remap_dataset.py.

Examples:
    # Dry-run config and dataset validation (no GPU/ultralytics required)
    python scripts/train_yolo_seg.py --dry-run

    # Train 9-class YOLO11n-seg baseline
    python scripts/train_yolo_seg.py --model yolo11n-seg.pt --epochs 100 --imgsz 640

    # Train a dimension-specific model (e.g. nature: Ferrous vs Non-Ferrous)
    python scripts/train_yolo_seg.py --dimension nature --epochs 80
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.remap_dataset import DEFAULT_SCHEMA_PATH, DEFAULT_SOURCE_DIR, remap_dataset

DEFAULT_DATA_YAML = REPO_ROOT / "dataset" / "Cleaned_Training_Data" / "dataset.yaml"


def validate_yolo_dataset_yaml(yaml_path: Path) -> dict:
    """Validate dataset.yaml structure and verify train/val directories contain paired files."""
    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict) or "names" not in cfg or "train" not in cfg or "val" not in cfg:
        raise ValueError(f"Invalid YOLO dataset.yaml format in {yaml_path}")

    base_path = Path(cfg.get("path", "."))
    if not base_path.is_absolute():
        base_path = (yaml_path.parent / base_path).resolve()

    split_counts = {}
    for split_key in ("train", "val"):
        img_dir = (base_path / cfg[split_key]).resolve()
        if not img_dir.exists():
            raise FileNotFoundError(f"Split directory not found for '{split_key}': {img_dir}")
        lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
        imgs = [p for p in img_dir.iterdir() if p.is_file()]
        lbls = [p for p in lbl_dir.iterdir() if p.is_file()] if lbl_dir.exists() else []
        split_counts[split_key] = {"images": len(imgs), "labels": len(lbls)}

    return {
        "yaml_path": str(yaml_path.resolve()),
        "resolved_root": str(base_path),
        "nc": cfg.get("nc", len(cfg["names"])),
        "names": cfg["names"],
        "splits": split_counts,
    }


def prepare_dataset_yaml(args: argparse.Namespace) -> Path:
    """Resolve dataset.yaml, optionally generating a dimension-remapped dataset first."""
    if args.dimension:
        out_dir = Path(args.remap_dir) if args.remap_dir else (REPO_ROOT / "dataset" / f"Training_Data_{args.dimension}")
        if args.dry_run:
            remap_dataset(
                source_dir=args.source_dir,
                schema_path=args.schema,
                dimension=args.dimension,
                dry_run=True,
            )
            return Path(args.source_dir) / "dataset.yaml"

        stats = remap_dataset(
            source_dir=args.source_dir,
            schema_path=args.schema,
            dimension=args.dimension,
            output_dir=out_dir,
            dry_run=False,
        )
        return Path(stats["yaml_path"])

    return Path(args.data).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a YOLO segmentation baseline on Aircraft Scrap.")
    parser.add_argument("--model", default="yolo11n-seg.pt", help="Pretrained YOLO-seg checkpoint (default: yolo11n-seg.pt)")
    parser.add_argument("--data", default=str(DEFAULT_DATA_YAML), help="Path to YOLO dataset.yaml")
    parser.add_argument("--dimension", help="Optional schema dimension to remap to before training (e.g., nature, shape_form)")
    parser.add_argument("--remap-dir", help="Output directory when --dimension is set")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR), help="Master dataset root when --dimension is set")
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA_PATH), help="Path to dimensions_schema.json")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image resolution")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience")
    parser.add_argument("--device", default=None, help="Device string (e.g. '0', 'cpu', or None for auto)")
    parser.add_argument("--project", default=str(REPO_ROOT / "runs" / "segment"), help="Output project directory")
    parser.add_argument("--name", default=None, help="Run name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset & print config without training")
    args = parser.parse_args(argv)

    run_name = args.name or (f"aircraft_scrap_{args.dimension}" if args.dimension else "aircraft_scrap_baseline")
    yaml_path = prepare_dataset_yaml(args)
    dataset_summary = validate_yolo_dataset_yaml(yaml_path)

    config_preview = {
        "model": args.model,
        "dimension": args.dimension or "master_9class",
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "device": args.device or "auto",
        "project": args.project,
        "name": run_name,
        "seed": args.seed,
        "dataset": dataset_summary,
    }
    print(json.dumps(config_preview, indent=2))

    if args.dry_run:
        print("\n[DRY RUN] Dataset and training configuration validated.")
        return 0

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "Error: 'ultralytics' is not installed. Install dependencies with:\n"
            "  pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(yaml_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "project": args.project,
        "name": run_name,
        "seed": args.seed,
        "exist_ok": True,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    val_metrics = model.val(data=str(yaml_path))

    summary = {
        "save_dir": str(results.save_dir),
        "box_map50": float(val_metrics.box.map50),
        "box_map50_95": float(val_metrics.box.map),
        "mask_map50": float(val_metrics.seg.map50),
        "mask_map50_95": float(val_metrics.seg.map),
    }
    summary_path = Path(results.save_dir) / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nValidation Metrics Summary:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
