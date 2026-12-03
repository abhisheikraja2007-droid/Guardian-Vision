import json
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_stage1_cache_index_and_mass():
    cache_dir = ROOT_DIR / "data" / "cache" / "stage1"
    idx_path = cache_dir / "cache_index.json"
    if not idx_path.exists():
        pytest.skip("Stage 1 cache not yet generated")
    data = json.loads(idx_path.read_text(encoding="utf-8"))
    assert data["samples_failed"] == 0
    assert len(data["records"]) > 0
    for rec in data["records"][:10]:
        p = ROOT_DIR / rec["cache_path"]
        assert p.exists()
        with np.load(p, allow_pickle=False) as d:
            dmap = d["density_map"]
            assert dmap.dtype == np.float32
            assert np.isfinite(dmap).all()
            assert (dmap >= 0).all()
            assert abs(float(dmap.sum()) - rec["annotation_count"]) < 1e-2
