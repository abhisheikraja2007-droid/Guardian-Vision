import argparse
import time
from pathlib import Path
import tempfile

from PIL import Image
from torch.utils.data import DataLoader

from datasets.base_dataset import SpatialSample
from datasets.spatial_loader import SpatialCrowdDataset, spatial_collate_fn


def benchmark_synthetic(num_samples: int = 8, num_workers: int = 0) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        samples = []
        for i in range(num_samples):
            p = tmp_dir / f"img_{i}.jpg"
            Image.new("RGB", (640, 480)).save(p)
            samples.append(
                SpatialSample(
                    dataset="benchmark",
                    image_path=str(p),
                    image_id=f"bench_{i}",
                    width=640,
                    height=480,
                    points=[[100.0, 100.0], [200.0, 200.0]],
                )
            )
        ds = SpatialCrowdDataset(samples, density_method="fixed")
        loader = DataLoader(ds, batch_size=1, num_workers=num_workers, collate_fn=spatial_collate_fn)
        t0 = time.perf_counter()
        for _ in loader:
            pass
        elapsed = time.perf_counter() - t0
        return {"samples": num_samples, "num_workers": num_workers, "elapsed_sec": round(elapsed, 4)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="shanghaitech")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    res = benchmark_synthetic(num_workers=args.num_workers)
    print(f"Benchmark ({args.dataset}, synthetic fallback): {res}")
