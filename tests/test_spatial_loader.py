from PIL import Image
from torch.utils.data import DataLoader

from datasets.base_dataset import SpatialSample
from datasets.spatial_loader import SpatialCrowdDataset, spatial_collate_fn


def test_spatial_loader_variable_resolution(tmp_path):
    p1 = tmp_path / "a.jpg"
    p2 = tmp_path / "b.jpg"
    Image.new("RGB", (64, 48)).save(p1)
    Image.new("RGB", (80, 60)).save(p2)

    samples = [
        SpatialSample(dataset="test", image_path=str(p1), image_id="a", width=64, height=48, points=[[10.0, 10.0]]),
        SpatialSample(dataset="test", image_path=str(p2), image_id="b", width=80, height=60, points=[[20.0, 20.0]]),
    ]
    ds = SpatialCrowdDataset(samples, density_method="fixed")
    loader = DataLoader(ds, batch_size=1, collate_fn=spatial_collate_fn, num_workers=0)
    batch = next(iter(loader))
    assert batch["image"].shape == (1, 3, 48, 64)
    assert batch["density_map"].shape == (1, 1, 48, 64)
