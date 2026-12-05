# Stage 2 Exp0 vs. Exp1 Ablation Report

**Project Root:** `E:\GRD`  
**Evaluation Split:** Unseen HT21 scenes `HT21-01` (`429` frames) & `HT21-04` (`997` frames); deterministic validation strides `[1, 3]` (`2,844` pairs)  
**Training Split:** `HT21-02` (`3,315` frames) & `HT21-03` (`1,000` frames); per-epoch random stride from `[1, 2, 3, 6]` (`4,313` base samples/epoch)

---

## Controlled Comparison

| Property | Stage 2 Exp0 (`stage2_continuity`) | Stage 2 Exp1 (`stage2_exp1`) |
|---|---|---|
| **Spatial backbone (`convnext_tiny`)** | Frozen (`requires_grad=False`) | **Fully frozen** (`requires_grad=False`, `.eval()`) |
| **FPN (`lat2..5`, `smooth2..4`)** | **Unfrozen at Epoch 6** (`lr=2e-5`, 17 tensors) | **Fully frozen** (`requires_grad=False`, `.eval()`) |
| **Forward flow supervision** | Continuity + feature cosine + fold + smoothness | **Symmetric** SSIM/Charbonnier + feature cosine + continuity + fold + smoothness |
| **Backward flow supervision** | **Zero gradient** (used only in non-differentiable FB mask; output `0.0`) | **Direct differentiable supervision** (`grad_norm=0.02152` at Ep 18) |
| **Photometric objective** | None | **Masked `0.85 * DSSIM + 0.15 * Charbonnier`** (stride-4 RGB) |
| **Spatial feature variance (`HT21-01` `p2`)** | `0.322776 -> 0.021345` (**15.1× collapse**, `cos_p90=0.99998`) | `0.322776 -> 0.322769` (**preserved**) |
| **Synthetic `translate_x12` (`+3.0` cells)** | `fwd_u_median=+0.1386`, `bwd_mag=0.0000` (**collapsed**) | **`fwd_u_median=+2.3193`**, **`bwd_u_median=-2.3342`** (`98.9%/99.6%` dir agree) |
| **FG/BG flow separation (`HT21-01` stride 3)** | `fg=0.1386` vs `bg=0.1390` (`1.00×`, flat bias) | **`fg=0.5215` vs `bg=0.1845` (`2.83×`)** |
| **FG/BG flow separation (`HT21-04` stride 3)** | `fg=0.1386` vs `bg=0.1390` (`1.00×`, flat bias) | **`fg=0.6228` vs `bg=0.4047` (`1.54×`)** |
| **Unseen-scene `val_loss`** | `0.0026` (Ep 15, degenerate low loss via feature collapse) | **`0.05580`** (Ep 18, meaningful photometric + feature warp objective) |
| **Checkpoint SHA-256** | `97E808E6A09B8A004C1598EEC849AE7C2FDBD9ED991C983B1B6E15A57FA60BFC` (Ep 15) | `2521D5AB2EE8F25CC8640385430F74988025CFBC1BC7456895B101A7BACD86DF` (Ep 18 `best_model.pt`) |

---

## Scientific Distinction

1. **Demonstrated implementation failure (Exp0):** Unfreezing FPN without a representation-diversity anchor caused spatial feature collapse (`15.1×` variance drop), while passing `flow_bwd` only to a thresholded mask left `flow_bwd_head` with zero gradients (`0.0`).
2. **Engineering correction (Exp1):** Freezing Stage 1 spatial weights in `.eval()` preserved `p2` diversity (`0.32277`), and symmetric bidirectional warping gave both flow heads finite, balanced gradients (`0.0216 / 0.0215`).
3. **Evidence of motion learning:** Exp1 recovers `+2.32 / -2.33` stride-4 cell displacements on `translate_x12` (`-76%` photometric error) and `1.54×–2.83×` higher flow on moving HT21 pedestrians than static/background regions.
4. **Generalization scope:** Verified on two unseen HT21 camera scenes (`HT21-01`, `HT21-04`); this does not establish universal optical-flow accuracy across arbitrary non-HT21 domains without further cross-dataset testing.
