# TensorRT FP16 Export & Benchmark Report

- **Script:** [eval/export_tensorrt.py](file:///E:/GRD/eval/export_tensorrt.py) (`Stage1ExportWrapper`, static input `1 x 3 x 576 x 1024`)
- **CPU Validation:** [tests/test_tensorrt_export.py](file:///E:/GRD/tests/test_tensorrt_export.py) passed.
- **GPU TensorRT Engine Build & Latency Benchmark:** `PENDING_STAGE2_COMPLETION` (deferred to avoid GPU contention with `task-497`).
