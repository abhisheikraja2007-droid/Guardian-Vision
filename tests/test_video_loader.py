from PIL import Image

from datasets.base_dataset import VideoSample
from datasets.video_loader import VideoCrowdDataset


def test_video_loader_chronological_and_camera_separation(tmp_path):
    paths = []
    for i in range(1, 5):
        p = tmp_path / f"f{i}.jpg"
        Image.new("RGB", (64, 48)).save(p)
        paths.append(p)

    samples = [
        VideoSample(dataset="crohd", sequence_id="seq1", camera_id="cam1", frame_id=3, frame_path=str(paths[2])),
        VideoSample(dataset="crohd", sequence_id="seq1", camera_id="cam1", frame_id=1, frame_path=str(paths[0])),
        VideoSample(dataset="crohd", sequence_id="seq1", camera_id="cam1", frame_id=2, frame_path=str(paths[1])),
        VideoSample(dataset="crohd", sequence_id="seq1", camera_id="cam2", frame_id=1, frame_path=str(paths[3])),
    ]
    ds = VideoCrowdDataset(samples, clip_length=2, temporal_stride=1)
    assert len(ds) == 2
    item = ds[0]
    assert item["frame_ids"] == [1, 2]
    assert item["frames"].shape == (2, 3, 48, 64)
