# Stage 1 Zero-Collapse & Latency Diagnosis

## 1. Root Cause of `train_loss=0.000001`, `val_loss=0.000001`, `MAE=535.05`

Inspection of [trainers/stage1_spatial.py](file:///E:/GRD/trainers/stage1_spatial.py) and [datasets/density_map.py](file:///E:/GRD/datasets/density_map.py) revealed:

1. **Sparse Pixel-Mean MSE (`F.mse_loss(..., reduction="mean")`):**
   - Each annotated person has total mass `1.0` spread across a `(H, W)` density map (e.g., `768 x 1024 = 786,432` pixels), so `gt_mean ~ 1e-4` and `mean(gt^2) ~ 1e-6`.
   - `F.mse_loss` divides the squared error by `B * H * W`, so predicting **all zeros** yields `loss ~ 0.000001` while `MAE = |0 - N| = 535.05`.
2. **Missing Count Loss (`L_count`):**
   - No explicit count-sum supervision (`|sum(pred) - N_gt| / (N_gt + 10)`) was included.
3. **Final `ReLU` Dead-Neuron Collapse:**
   - `density_head` ended with `nn.ReLU(inplace=True)`. Negative pre-activations zeroed out both predictions and gradients. Replacing with `nn.Softplus()` preserves nonnegativity with smooth nonzero gradients.

## 2. Root Cause of `1,536.4s` Runtime (28 Images)

- [datasets/spatial_loader.py](file:///E:/GRD/datasets/spatial_loader.py) called `generate_density_map(..., method="adaptive")` on every `__getitem__` call.
- [datasets/density_map.py](file:///E:/GRD/datasets/density_map.py) allocated a full `(out_h, out_w)` array and ran a full-image `scipy.ndimage.gaussian_filter` **per person**, causing ~1,500 full-image 2D convolutions per dense image on CPU.
