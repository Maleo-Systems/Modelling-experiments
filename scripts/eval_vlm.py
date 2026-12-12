"""
eval_vlm.py
-----------
Evaluate VLM predictions against dataset/Cleaned_Training_Data ground truth.

Supports two modes:
1. Offline scoring from a saved JSON predictions file (--predictions-file), requiring no GPU.
   Expected JSON format: {"<image_id>": "<raw_vlm_output_str>" | [obj_dicts...], ...}
   or a list of {"id": "<image_id>", "prediction": "<raw_str>" | [obj_dicts...]}.
2. Live evaluation from a Qwen2.5-VL LoRA adapter directory (--adapter-dir),
   supporting CUDA, Intel XPU, Apple MPS, and CPU.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.eval_utils import evaluate_dataset_predictions, parse_vlm_json
from dataset.vlm_loader import (
    CleanedScrapPolygonVLMDataset,
    CleanedScrapVLMDataset,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DEFAULT_POLYGON_MAX_PIXELS,
)

DEFAULT_DATA_DIR = REPO_ROOT / "dataset" / "Cleaned_Training_Data"
DEFAULT_SCHEMA = REPO_ROOT / "dataset" / "dimensions_schema.json"


def _load_predictions_map(predictions_file: Path) -> dict[str, object]:
    with open(predictions_file, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        mapping = {}
        for item in raw:
            if isinstance(item, dict) and "id" in item:
                mapping[item["id"]] = item.get("prediction", item.get("pred_objects", []))
        return mapping
    raise ValueError(f"Unsupported predictions JSON structure in {predictions_file}")


def evaluate_saved_predictions(
    predictions_file: Path,
    dataset: CleanedScrapVLMDataset,
    iou_threshold: float = 0.5,
    iou_mode: str = "bbox",
) -> dict:
    pred_map = _load_predictions_map(predictions_file)
    records = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        raw_pred = pred_map.get(item["id"], [])
        if isinstance(raw_pred, str):
            pred_objs, is_valid = parse_vlm_json(raw_pred)
        elif isinstance(raw_pred, list):
            pred_objs = [x for x in raw_pred if isinstance(x, dict)]
            is_valid = len(pred_objs) == len(raw_pred)
        else:
            pred_objs, is_valid = [], False

        records.append({
            "id": item["id"],
            "gt_objects": item["objects"],
            "pred_objects": pred_objs,
            "json_valid": is_valid,
        })

    return evaluate_dataset_predictions(records, iou_threshold=iou_threshold, iou_mode=iou_mode)


def resolve_inference_device(torch_mod, force_4bit: bool | None = None) -> tuple[str, object, bool]:
    """Select local device, dtype, and whether to use 4-bit bitsandbytes quantization."""
    has_bnb = importlib.util.find_spec("bitsandbytes") is not None
    if torch_mod.cuda.is_available():
        use_bf16 = torch_mod.cuda.is_bf16_supported()
        dtype = torch_mod.bfloat16 if use_bf16 else torch_mod.float16
        use_4bit = has_bnb if force_4bit is None else force_4bit
        return "cuda", dtype, use_4bit
    if hasattr(torch_mod, "xpu") and torch_mod.xpu.is_available():
        use_bf16 = torch_mod.xpu.is_bf16_supported() if hasattr(torch_mod.xpu, "is_bf16_supported") else True
        dtype = torch_mod.bfloat16 if use_bf16 else torch_mod.float16
        return "xpu:0", dtype, bool(force_4bit) if force_4bit is not None else False
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return "mps", torch_mod.float16, bool(force_4bit) if force_4bit is not None else False
    return "cpu", torch_mod.float32, bool(force_4bit) if force_4bit is not None else False


def run_live_adapter_eval(
    adapter_dir: Path,
    dataset: CleanedScrapVLMDataset,
    base_model: str,
    max_new_tokens: int,
    iou_threshold: float,
    iou_mode: str = "bbox",
    load_in_4bit: bool | None = None,
    save_predictions: Path | None = None,
) -> dict:
    try:
        import torch
        import transformers
        from peft import PeftModel
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as exc:
        raise ImportError(
            "VLM inference requires transformers, peft, and qwen-vl-utils. "
            "Install via: pip install -r requirements-vlm.txt"
        ) from exc

    device, model_dtype, use_4bit = resolve_inference_device(torch, force_4bit=load_in_4bit)
    dtype_kwarg = (
        {"dtype": model_dtype}
        if int(transformers.__version__.split(".")[0]) >= 5
        else {"torch_dtype": model_dtype}
    )

    processor = AutoProcessor.from_pretrained(
        str(adapter_dir) if (adapter_dir / "preprocessor_config.json").exists() else base_model,
        min_pixels=dataset.min_pixels,
        max_pixels=dataset.max_pixels,
    )

    if use_4bit:
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=model_dtype,
            bnb_4bit_use_double_quant=True,
        )
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            **dtype_kwarg,
        )
    else:
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(base_model, **dtype_kwarg).to(device)

    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()

    raw_predictions = {}
    records = []
    for idx in range(len(dataset)):
        item = dataset[idx]
        image_part = {"type": "image", "image": item["image"]}
        if dataset.resize_to_model_space:
            image_part["min_pixels"] = dataset.min_pixels
            image_part["max_pixels"] = dataset.max_pixels
        messages = [
            {
                "role": "user",
                "content": [
                    image_part,
                    {"type": "text", "text": item["prompt"]},
                ],
            }
        ]
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        img_inputs, _ = process_vision_info([messages])
        inputs = processor(text=[prompt_text], images=img_inputs, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
        raw_out = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        raw_predictions[item["id"]] = raw_out

        pred_objs, is_valid = parse_vlm_json(raw_out)
        records.append({
            "id": item["id"],
            "gt_objects": item["objects"],
            "pred_objects": pred_objs,
            "json_valid": is_valid,
        })

    if save_predictions:
        save_predictions.parent.mkdir(parents=True, exist_ok=True)
        save_predictions.write_text(json.dumps(raw_predictions, indent=2) + "\n", encoding="utf-8")

    return evaluate_dataset_predictions(records, iou_threshold=iou_threshold, iou_mode=iou_mode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate VLM predictions on Aircraft Scrap.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions-file", help="Path to saved JSON predictions for offline scoring")
    group.add_argument("--adapter-dir", help="Path to saved LoRA/QLoRA adapter directory for live inference")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-VL-3B-Instruct", help="Base HF model ID")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Dataset directory")
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA), help="Path to dimensions_schema.json")
    parser.add_argument("--split", default="val", choices=["train", "val"], help="Dataset split")
    parser.add_argument("--iou-eval", type=float, default=0.5, help="IoU threshold for matching")
    parser.add_argument("--iou-mode", default="bbox", choices=["bbox", "polygon"], help="IoU matching geometry")
    parser.add_argument("--include-polygons", action="store_true", help="Load polygon targets and defaults")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Max generation tokens in live mode")
    parser.add_argument("--load-in-4bit", action="store_true", default=None, help="Force 4-bit bitsandbytes quantization")
    parser.add_argument("--save-predictions", help="Optional path to save raw model outputs in live mode")
    parser.add_argument("--output", help="Optional JSON path to save computed metrics")
    args = parser.parse_args(argv)

    use_polygons = args.include_polygons or args.iou_mode == "polygon"
    if use_polygons:
        dataset = CleanedScrapPolygonVLMDataset(
            data_dir=args.data_dir,
            schema_path=args.schema,
            split=args.split,
            min_pixels=DEFAULT_MIN_PIXELS,
            max_pixels=DEFAULT_POLYGON_MAX_PIXELS,
            resize_to_model_space=True,
        )
    else:
        dataset = CleanedScrapVLMDataset(
            data_dir=args.data_dir,
            schema_path=args.schema,
            split=args.split,
            min_pixels=DEFAULT_MIN_PIXELS,
            max_pixels=DEFAULT_MAX_PIXELS,
            resize_to_model_space=True,
        )

    if args.predictions_file:
        metrics = evaluate_saved_predictions(
            Path(args.predictions_file),
            dataset,
            iou_threshold=args.iou_eval,
            iou_mode=args.iou_mode,
        )
    else:
        try:
            metrics = run_live_adapter_eval(
                adapter_dir=Path(args.adapter_dir),
                dataset=dataset,
                base_model=args.base_model,
                max_new_tokens=args.max_new_tokens,
                iou_threshold=args.iou_eval,
                iou_mode=args.iou_mode,
                load_in_4bit=args.load_in_4bit,
                save_predictions=Path(args.save_predictions) if args.save_predictions else None,
            )
        except ImportError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    print(json.dumps(metrics, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Saved metrics to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
