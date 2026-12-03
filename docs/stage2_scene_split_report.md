# Stage 2 CroHD / HT21 Scene Split Report

- **Dataset Root:** `E:\GRD\data\raw\crohd\HT21\train`
- **Verified Sequences (`seqinfo.ini`):**
  - `HT21-01`: `429` frames, `25` fps, `1920x1080`, `cam_motion=True` -> **Validation**
  - `HT21-02`: `3,315` frames, `25` fps, `1920x1080`, `cam_motion=True` -> **Train**
  - `HT21-03`: `1,000` frames, `25` fps, `1920x1080`, `cam_motion=False` -> **Train**
  - `HT21-04`: `997` frames, `25` fps, `1920x1080`, `cam_motion=True` -> **Validation**
- **Disjoint Split:** `train_scenes = [HT21-02, HT21-03]` (`4,315` frames) vs `val_scenes = [HT21-01, HT21-04]` (`1,426` frames), zero sequence overlap.
