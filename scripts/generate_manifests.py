import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.validate_datasets import validate_all

ROOT_DIR = Path(__file__).resolve().parent.parent


def generate_manifest() -> Path:
    with open(ROOT_DIR / "configs" / "datasets.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["datasets"]

    val_summary = validate_all()
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": {},
    }
    for key, dcfg in cfg.items():
        manifest["datasets"][key] = {
            "name": dcfg["name"],
            "group": dcfg["group"],
            "priority": dcfg["priority"],
            "source_type": dcfg["source_type"],
            "source": dcfg.get("url") or dcfg.get("kaggle_slug"),
            "annotation_format": dcfg["annotation_format"],
            "validation": val_summary.get(key, {"status": "not_run"}),
        }

    out_dir = ROOT_DIR / "data" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dataset_manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out_path


if __name__ == "__main__":
    path = generate_manifest()
    print(f"Manifest written to {path}")
