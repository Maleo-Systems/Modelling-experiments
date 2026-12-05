import ast
import json
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.consolidate_and_deduplicate import run as deduplicate_run
from dataset.eval_utils import compute_iou, evaluate_dataset_predictions, match_predictions_to_gt, parse_vlm_json
from dataset.inference_decoder import MultiDimDecoder
from dataset.remap_dataset import remap_dataset
from dataset.vlm_loader import (
    CleanedScrapVLMDataset,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    rescale_bbox,
    smart_resize,
)
from scripts.eval_vlm import evaluate_saved_predictions, resolve_inference_device
from scripts.train_yolo_seg import main as train_yolo_main

CLEAN_DATA_DIR = REPO_ROOT / "dataset" / "Cleaned_Training_Data"
SCHEMA_PATH = REPO_ROOT / "dataset" / "dimensions_schema.json"


def test_dataset_integrity_and_schema():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))["classes"]
    yaml_cfg = yaml.safe_load((CLEAN_DATA_DIR / "dataset.yaml").read_text(encoding="utf-8"))

    assert yaml_cfg["nc"] == 9
    assert yaml_cfg["path"] == "."
    for cid, name in yaml_cfg["names"].items():
        assert schema[str(cid)]["raw_name"] == name

    train_imgs = list((CLEAN_DATA_DIR / "images" / "train").glob("*.jpg"))
    val_imgs = list((CLEAN_DATA_DIR / "images" / "val").glob("*.jpg"))
    assert len(train_imgs) == 207
    assert len(val_imgs) == 51


def test_consolidate_and_deduplicate_handles_unlabeled_and_conflicts(tmp_path):
    src = tmp_path / "raw"
    dst = tmp_path / "clean"
    for split in ("train", "val"):
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)

    # Create distinct images + duplicates
    img_a = Image.new("RGB", (64, 64), color=(10, 20, 30))
    img_b = Image.new("RGB", (64, 64), color=(200, 10, 10))
    img_c = Image.new("RGB", (64, 64), color=(10, 200, 10))
    img_unlabeled = Image.new("RGB", (64, 64), color=(90, 90, 90))

    # Train-val leakage (img_a in both train and val)
    img_a.save(src / "images" / "train" / "sample_a.jpg")
    (src / "labels" / "train" / "sample_a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    img_a.save(src / "images" / "val" / "sample_a.jpg")
    (src / "labels" / "val" / "sample_a.txt").write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")

    # Cross-class conflict in train (img_b with 1 line vs 2 lines -> keep richer 2-line sample)
    img_b.save(src / "images" / "train" / "conflict_small.jpg")
    (src / "labels" / "train" / "conflict_small.txt").write_text("6 0.1 0.1 0.5 0.1 0.5 0.5\n", encoding="utf-8")
    img_b.save(src / "images" / "train" / "conflict_rich.jpg")
    (src / "labels" / "train" / "conflict_rich.txt").write_text(
        "8 0.1 0.1 0.4 0.1 0.4 0.4\n8 0.5 0.5 0.8 0.5 0.8 0.8\n", encoding="utf-8"
    )

    # Normal val image
    img_c.save(src / "images" / "val" / "sample_c.jpg")
    (src / "labels" / "val" / "sample_c.txt").write_text("4 0.2 0.2 0.8 0.2 0.8 0.8\n", encoding="utf-8")

    # Unlabeled image (must not crash)
    img_unlabeled.save(src / "images" / "train" / "unlabeled.jpg")

    summary = deduplicate_run(source_dir=src, output_dir=dst, schema_path=SCHEMA_PATH)
    assert summary["total_raw_source_samples"] == 6
    assert summary["total_cleaned_samples"] == 4
    assert summary["total_duplicates_resolved"] == 2
    assert (dst / "images" / "train" / "conflict_rich.jpg").exists()
    assert not (dst / "images" / "train" / "conflict_small.jpg").exists()
    assert (dst / "images" / "train" / "unlabeled.jpg").exists()
    assert not (dst / "images" / "val" / "sample_a.jpg").exists()

    with pytest.raises(FileNotFoundError):
        deduplicate_run(source_dir=tmp_path / "does_not_exist", output_dir=dst, schema_path=SCHEMA_PATH)


def test_remap_dataset_dry_run_and_write(tmp_path):
    with pytest.raises(ValueError):
        remap_dataset(CLEAN_DATA_DIR, SCHEMA_PATH, dimension="nature", output_dir=None, dry_run=False)

    out_dir = tmp_path / "Training_Data_Nature"
    stats = remap_dataset(CLEAN_DATA_DIR, SCHEMA_PATH, dimension="nature", output_dir=out_dir, dry_run=False)
    assert stats["names"] == ["Ferrous", "Non-Ferrous"]
    assert stats["splits"]["train"]["total_images"] == 207
    assert stats["splits"]["val"]["total_images"] == 51

    cfg = yaml.safe_load((out_dir / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["path"] == "."
    assert cfg["nc"] == 2
    assert cfg["names"] == {0: "Ferrous", 1: "Non-Ferrous"}


def test_inference_decoder():
    decoder = MultiDimDecoder(SCHEMA_PATH)
    profile = decoder.decode(4)
    assert profile["alloy_grade"] == "Steel_300M"
    assert profile["magnetic"] is True
    assert decoder.query({"nature": "Ferrous"}) == [4, 5]


def test_vlm_loader_and_smart_resize_alignment():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as hf_smart_resize

    for h, w in [(159, 227), (500, 500), (1000, 1000), (3072, 4608)]:
        assert smart_resize(h, w, factor=28, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS) == (
            hf_smart_resize(h, w, factor=28, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS)
        )

    train_ds = CleanedScrapVLMDataset(CLEAN_DATA_DIR, SCHEMA_PATH, split="train")
    val_ds = CleanedScrapVLMDataset(CLEAN_DATA_DIR, SCHEMA_PATH, split="val")
    assert len(train_ds) == 207
    assert len(val_ds) == 51

    sample = val_ds[20]
    rw, rh = sample["resized_size"]
    ow, oh = sample["orig_size"]
    assert rw % 28 == 0 and rh % 28 == 0
    for obj in sample["objects"]:
        x1, y1, x2, y2 = obj["bbox_2d"]
        assert 0 <= x1 < x2 <= rw
        assert 0 <= y1 < y2 <= rh
        ox1, oy1, ox2, oy2 = rescale_bbox(obj["bbox_2d"], sample["resized_size"], sample["orig_size"])
        assert 0 <= ox1 < ox2 <= ow
        assert 0 <= oy1 < oy2 <= oh


def test_eval_utils_and_eval_vlm_offline(tmp_path):
    fenced = 'Here is the result:\n```json\n[{"bbox_2d": [10, 20, 110, 120], "shape": "Plate"}]\n```'
    objs, ok = parse_vlm_json(fenced)
    assert ok is True
    assert len(objs) == 1 and objs[0]["shape"] == "Plate"

    bad_objs, bad_ok = parse_vlm_json("not json at all")
    assert bad_ok is False and bad_objs == []

    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)

    matches, un_p, un_g = match_predictions_to_gt(
        [{"bbox_2d": [0, 0, 10, 10]}],
        [{"bbox_2d": [1, 1, 10, 10]}],
        iou_threshold=0.5,
    )
    assert len(matches) == 1 and un_p == [] and un_g == []

    # Score perfect predictions on val_ds
    val_ds = CleanedScrapVLMDataset(CLEAN_DATA_DIR, SCHEMA_PATH, split="val")
    perfect_preds = {val_ds[i]["id"]: val_ds[i]["target_json"] for i in range(len(val_ds))}
    pred_file = tmp_path / "perfect_preds.json"
    pred_file.write_text(json.dumps(perfect_preds), encoding="utf-8")

    metrics = evaluate_saved_predictions(pred_file, val_ds, iou_threshold=0.5)
    assert metrics["num_images"] == 51
    assert metrics["json_validity_rate"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["exact_all_attributes_accuracy"] == 1.0


def test_train_yolo_seg_dry_run():
    assert train_yolo_main(["--dry-run"]) == 0
    assert train_yolo_main(["--dimension", "nature", "--dry-run"]) == 0


def test_notebook_valid_and_masking_logic():
    nb_path = REPO_ROOT / "notebooks" / "VLM_FineTuning_Aircraft_Scrap.ipynb"
    nb_raw = nb_path.read_text(encoding="utf-8")
    assert "google.colab" not in nb_raw
    assert "/content/drive" not in nb_raw

    nb = json.loads(nb_raw)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 11

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            clean_src = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
            ast.parse(clean_src)

    # Test local device selection from Cell 2
    import torch

    cell2_src = "".join(nb["cells"][2]["source"])
    cell2_fn_lines = []
    for ln in cell2_src.splitlines():
        if ln.startswith("FORCE_4BIT"):
            break
        cell2_fn_lines.append(ln)
    ns2 = {}
    exec("\n".join(cell2_fn_lines), ns2)
    backend = ns2["detect_local_backend"]()
    assert backend["device"] in {"cuda", "xpu", "mps", "cpu"}
    dev, dtype, use_4bit = resolve_inference_device(torch)
    assert dev in {"cuda", "xpu:0", "mps", "cpu"}
    assert dtype in {torch.bfloat16, torch.float16, torch.float32}
    assert isinstance(use_4bit, bool)

    # Extract and test _find_assistant_response_start helper from Cell 7
    cell7_src = "".join(nb["cells"][7]["source"])
    helper_lines = []
    for ln in cell7_src.splitlines():
        if ln.startswith("def collate_fn"):
            break
        if not ln.startswith("from qwen_vl_utils"):
            helper_lines.append(ln)
    ns = {}
    exec("\n".join(helper_lines), ns)
    find_start = ns["_find_assistant_response_start"]

    class DummyTokenizer:
        def encode(self, text, add_special_tokens=False):
            mapping = {
                "<|im_start|>assistant\n": [151644, 77091, 198],
                "<|im_start|>assistant": [151644, 77091],
            }
            return mapping[text]

    tok = DummyTokenizer()
    assert find_start([1, 2, 151644, 77091, 198, 55, 66], tok) == 5
    # Merged '\n[' token (e.g. token 999 instead of 198)
    assert find_start([1, 2, 151644, 77091, 999, 55, 66], tok) == 4
