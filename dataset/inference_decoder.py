"""
inference_decoder.py
--------------------
Demonstrates how to decode standard YOLO detection/segmentation results into
rich multi-dimensional predictions using dimensions_schema.json.

Usage example:
    from inference_decoder import MultiDimDecoder
    decoder = MultiDimDecoder()
    rich_result = decoder.decode(class_id=4)
"""

import json
from pathlib import Path


class MultiDimDecoder:
    def __init__(self, schema_path="dataset/dimensions_schema.json"):
        schema_file = Path(schema_path)
        if not schema_file.exists():
            raise FileNotFoundError(f"Schema not found: {schema_path}")
        with open(schema_file, "r", encoding="utf-8") as f:
            self.schema = json.load(f)
        self.classes = self.schema["classes"]

    def decode(self, class_id: int) -> dict:
        """Returns the full multi-dimensional profile for a predicted class ID."""
        cid_str = str(class_id)
        if cid_str not in self.classes:
            return {"error": f"Unknown class ID: {class_id}"}
        return {"class_id": class_id, **self.classes[cid_str]}

    def query(self, filters: dict) -> list[int]:
        """Find all class IDs matching specific criteria (e.g., {'nature': 'Ferrous', 'shape_form': 'Sheet'})."""
        matching_cids = []
        for cid, info in self.classes.items():
            match = True
            for k, v in filters.items():
                if info.get(k) != v:
                    match = False
                    break
            if match:
                matching_cids.append(int(cid))
        return matching_cids


if __name__ == "__main__":
    decoder = MultiDimDecoder()
    print("\n--- Example 1: Decode Class ID 4 ---")
    print(json.dumps(decoder.decode(4), indent=2))

    print("\n--- Example 2: Query all Ferrous items ---")
    print("Ferrous Class IDs:", decoder.query({"nature": "Ferrous"}))

    print("\n--- Example 3: Query all Sheet items ---")
    print("Sheet Class IDs:", decoder.query({"shape_form": "Sheet"}))
