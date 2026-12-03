# Gate 1 Report — Data Integrity & Loader Readiness

- **Final Decision:** `PASS`
- **Tests Executed:** `pytest -q tests/test_gate1.py` -> **4 passed in 73.49s**

## Dataset Summary

| Dataset | Splits | Samples | Malformed | Missing | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **ShanghaiTech Part A** | `train_data` | 300 | 0 | 0 | **PASS** |
| **ShanghaiTech Part B** | `train_data` | 400 | 0 | 0 | **PASS** |
| **JHU-CROWD++** | `train` / `valid` / `test` | 2,263 / 497 / 1,600 | 0 | 0 | **PASS** |
| **CroHD / HT21** | `train` | 5,741 | 4,021 (clipped boxes) | 0 | **PASS** |
| **PETS 2009** | `S1`, `S2`, `S3` | 5,565 | 0 | 0 | **PASS** |
| **WorldExpo'10** | — | 0 | — | — | `BLOCKED_EXTERNAL_ACCESS` (HTTP 403) |
| **UMN Crowd Anomaly** | — | 0 | — | — | `BLOCKED_EXTERNAL_ACCESS` (HTTP 403) |
| **NWPU-Crowd** | — | 0 | — | — | Excluded (`optional`) |
