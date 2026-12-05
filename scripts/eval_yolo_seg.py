"""
eval_yolo_seg.py
----------------
Evaluate a trained 9-class YOLO segmentation model both on standard Ultralytics Box/Mask mAP
and on multi-dimensional attribute accuracy (via MultiDimDecoder + eval_utils) for direct
comparison against the Qwen2.5-VL fine-tuned model.

Example:
    python scripts/eval_yolo_seg.py --weights runs/segment/aircraft_scrap_baseline/weights/best.pt
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.eval_utils import evaluate_dataset_predictions
from dataset.inference_decoder import MultiDimDecoder
from dataset.vlm_loader import CleanedScrapVLMDataset

DEFAULT_DATA_DIR = REPO_ROOT / "dataset" / "Cleaned_Training_Data"
DEFAULT_SCHEMA = REPO_ROOT / "dataset" / "dimensions_schema.json"


def decode_yolo_boxes_to_objects(boxes, decoder: MultiDimDecoder) -> list[dict]:
    """Convert Ultralytics result.boxes into the shared multi-dimensional object schema."""
    objects = []
    if boxes is None or len(boxes) == 0:
        return objects

    xyxy_list = boxes.xyxy.cpu().tolist()
    cls_list = [int(c) for c in boxes.cls.cpu().tolist()]
    for coords, cid in zip(xyxy_list, cls_list):
        decoded = decoder.decode(cid)
        if "error" in decoded:
            continue
        x1, y1, x2, y2 = coords
        objects.append({
            "bbox_2d": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
            "shape": decoded.get("shape_form"),
            "nature": decoded.get("nature"),
            "base_material": decoded.get("base_material"),
            "alloy_grade": decoded.get("alloy_grade"),
            "magnetic": decoded.get("magnetic"),
        })
    return objects


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO-seg weights with multi-dimensional decoding.")
    parser.add_argument("--weights", required=True, help="Path to trained YOLO .pt weights")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Dataset root containing dataset.yaml")
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA), help="Path to dimensions_schema.json")
    parser.add_argument("--split", default="val", choices=["train", "val"], help="Split to evaluate on")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for prediction")
    parser.add_argument("--iou-eval", type=float, default=0.5, help="IoU threshold for matching & attribute scoring")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--output", help="Optional JSON path to save full evaluation metrics")
    args = parser.parse_args(argv)

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Error: Weights file not found: {weights_path}", file=sys.stderr)
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: 'ultralytics' is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 1

    data_dir = Path(args.data_dir).resolve()
    yaml_path = data_dir / "dataset.yaml"
    decoder = MultiDimDecoder(args.schema)

    # Load ground truth in original image pixel coordinates to match YOLO predictions
    gt_dataset = CleanedScrapVLMDataset(
        data_dir=data_dir,
        schema_path=args.schema,
        split=args.split,
        resize_to_model_space=False,
    )

    model = YOLO(str(weights_path))
    val_res = model.val(data=str(yaml_path), imgsz=args.imgsz, split=args.split)

    eval_records = []
    for idx in range(len(gt_dataset)):
        sample = gt_dataset[idx]
        pred_results = model.predict(sample["image_path"], conf=args.conf, imgsz=args.imgsz, verbose=False)
        pred_objs = decode_yolo_boxes_to_objects(pred_results[0].boxes, decoder) if pred_results else []
        eval_records.append({
            "id": sample["id"],
            "gt_objects": sample["objects"],
            "pred_objects": pred_objs,
            "json_valid": True,
        })

    multi_dim_metrics = evaluate_dataset_predictions(eval_records, iou_threshold=args.iou_eval)
    report = {
        "weights": str(weights_path),
        "split": args.split,
        "yolo_native_metrics": {
            "box_map50": round(float(val_res.box.map50), 4),
            "box_map50_95": round(float(val_res.box.map), 4),
            "mask_map50": round(float(val_res.seg.map50), 4),
            "mask_map50_95": round(float(val_res.seg.map), 4),
        },
        "multidim_decoded_metrics": multi_dim_metrics,
    }

    print(json.dumps(report, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved evaluation report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
