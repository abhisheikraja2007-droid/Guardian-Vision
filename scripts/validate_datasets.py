import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from datasets.parsers import (
    parse_crohd,
    parse_jhu_crowd,
    parse_nwpu,
    parse_pets2009,
    parse_shanghaitech,
    parse_umn,
    parse_worldexpo,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def validate_all() -> dict:
    raw = ROOT_DIR / "data" / "raw"
    results = {
        "shanghaitech_A": parse_shanghaitech(raw / "shanghaitech", "part_A", "train_data"),
        "shanghaitech_B": parse_shanghaitech(raw / "shanghaitech", "part_B", "train_data"),
        "worldexpo": parse_worldexpo(raw / "worldexpo", "train"),
        "jhu_crowd": parse_jhu_crowd(raw / "jhu_crowd", "train"),
        "nwpu": parse_nwpu(raw / "nwpu", "train"),
        "crohd": parse_crohd(raw / "crohd", "train"),
        "pets2009": parse_pets2009(raw / "pets2009"),
        "umn": parse_umn(raw / "umn"),
    }
    summary = {}
    for k, v in results.items():
        summary[k] = {
            "status": v["status"],
            "sample_count": len(v["samples"]),
            "malformed_count": len(v["malformed"]),
            "missing_count": len(v["missing"]),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-available", action="store_true")
    args = parser.parse_args()
    summary = validate_all()
    print(json.dumps(summary, indent=2))
