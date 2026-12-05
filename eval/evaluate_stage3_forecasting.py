import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.temporal_extrapolator import CrowdTemporalExtrapolator
from trainers.stage3_temporal import build_sequence_windows


def constant_velocity_baseline(x_last: torch.Tensor, horizons_sec: list[float]) -> torch.Tensor:
    """
    Advect rho_norm (ch 0) using last observed (vx, vy) in stride-4 cells/sec -> 16x16 grid cells/sec.
    vx_grid = vx / (256 / 16) = vx / 16.0; vy_grid = vy / (144 / 16) = vy / 9.0.
    """
    b, _, h, w = x_last.shape
    ys = torch.linspace(-1.0, 1.0, h, device=x_last.device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, w, device=x_last.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, h, w, 2)

    vx_norm = (x_last[:, 1] / 16.0) * (2.0 / max(w - 1, 1))
    vy_norm = (x_last[:, 2] / 9.0) * (2.0 / max(h - 1, 1))

    preds = []
    for hz in horizons_sec:
        # Backward-warp rho_norm from (x - v*h) to x
        sg = torch.stack([base_grid[..., 0] - vx_norm * hz, base_grid[..., 1] - vy_norm * hz], dim=-1)
        rho_adv = F.grid_sample(x_last[:, 0:1].float(), sg, mode="bilinear", padding_mode="border", align_corners=True)
        out = x_last.clone()
        out[:, 0:1] = rho_adv
        preds.append(out)
    return torch.stack(preds, dim=1)


def evaluate_predictions(
    preds: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    scales: torch.Tensor,
    horizons_sec: list[float],
    channel_names: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {"horizons": {}}
    all_norm_errs = []
    for k, hz in enumerate(horizons_sec):
        valid = masks[:, k] > 0.5
        if not valid.any():
            continue
        p = preds[valid, k]
        t = targets[valid, k]
        diff = (p - t).abs()
        norm_diff = (diff / scales.view(1, -1, 1, 1)).mean(dim=(1, 2, 3))
        all_norm_errs.append(norm_diff)
        ch_mae = {channel_names[c]: round(float(diff[:, c].mean().item()), 6) for c in range(len(channel_names))}
        out["horizons"][f"{hz}s"] = {
            "count": int(valid.sum().item()),
            "norm_l1_mean": round(float(norm_diff.mean().item()), 6),
            "norm_l1_p90": round(float(torch.quantile(norm_diff, 0.90).item()), 6),
            "overall_mae": round(float(diff.mean().item()), 6),
            "overall_rmse": round(float(torch.sqrt((diff**2).mean()).item()), 6),
            "channel_mae": ch_mae,
        }
    cat = torch.cat(all_norm_errs, dim=0)
    out["aggregate_norm_l1"] = round(float(cat.mean().item()), 6)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 4: Stage 3 Unseen-Scene Forecasting Evaluation")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "stage3_temporal.yaml"))
    parser.add_argument("--ckpt", default=str(PROJECT_ROOT / "runs" / "stage3_temporal" / "checkpoints" / "best_model.pt"))
    parser.add_argument("--out-json", default=str(PROJECT_ROOT / "runs" / "stage3_temporal" / "reports" / "gate4_results.json"))
    parser.add_argument("--out-md", default=str(PROJECT_ROOT / "reports" / "stage3_gate4_forecasting.md"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    spec = yaml.safe_load((PROJECT_ROOT / cfg["data"]["channel_spec"]).read_text(encoding="utf-8"))
    channel_names = [c["name"] for c in spec["channels"]]
    horizons = [float(h) for h in cfg["data"]["horizons_sec"]]
    eval_scenes = list(cfg["data"]["eval_scenes"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    scales = torch.tensor(ckpt["channel_scales"], dtype=torch.float32, device=device)

    model = CrowdTemporalExtrapolator(
        in_channels=int(cfg["model"]["in_channels"]),
        grid_size=int(cfg["model"]["grid_size"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        num_layers=int(cfg["model"]["num_layers"]),
        dropout=float(cfg["model"]["dropout"]),
        num_horizons=len(horizons),
        noise_std=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    cache_dir = PROJECT_ROOT / cfg["data"]["grid_cache_dir"]
    seq_grids, windows = build_sequence_windows(
        cache_dir,
        eval_scenes,
        seq_len=int(cfg["data"]["seq_len"]),
        frame_stride=int(cfg["data"]["frame_stride"]),
        horizons_sec=horizons,
        max_mismatch_sec=float(cfg["data"]["max_timestamp_mismatch_sec"]),
    )

    x_all = torch.from_numpy(np.stack([seq_grids[w["seq"]][w["idxs"]] for w in windows], axis=0))
    y_all = torch.from_numpy(np.stack([seq_grids[w["seq"]][w["target_idxs"]] for w in windows], axis=0)).to(device)
    m_all = torch.from_numpy(np.array([w["target_mask"] for w in windows], dtype=np.float32)).to(device)

    gru_preds_list, pers_list, cvel_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(x_all), 64):
            xb = x_all[i : i + 64].to(device)
            gru_preds_list.append(model(xb))
            x_last = xb[:, -1]
            pers_list.append(x_last.unsqueeze(1).expand(-1, len(horizons), -1, -1, -1))
            cvel_list.append(constant_velocity_baseline(x_last, horizons))

    gru_preds = torch.cat(gru_preds_list, dim=0)
    pers_preds = torch.cat(pers_list, dim=0)
    cvel_preds = torch.cat(cvel_list, dim=0)

    results: dict[str, Any] = {
        "checkpoint_epoch": int(ckpt["epoch"]),
        "eval_scenes": eval_scenes,
        "total_eval_windows": len(windows),
        "overall": {
            "persistence": evaluate_predictions(pers_preds, y_all, m_all, scales, horizons, channel_names),
            "constant_velocity": evaluate_predictions(cvel_preds, y_all, m_all, scales, horizons, channel_names),
            "gru_extrapolator": evaluate_predictions(gru_preds, y_all, m_all, scales, horizons, channel_names),
        },
        "per_scene": {},
    }
    seqs_arr = np.array([w["seq"] for w in windows])
    for seq in eval_scenes:
        idx = torch.from_numpy(seqs_arr == seq).to(device)
        results["per_scene"][seq] = {
            "windows": int(idx.sum().item()),
            "persistence": evaluate_predictions(pers_preds[idx], y_all[idx], m_all[idx], scales, horizons, channel_names),
            "constant_velocity": evaluate_predictions(cvel_preds[idx], y_all[idx], m_all[idx], scales, horizons, channel_names),
            "gru_extrapolator": evaluate_predictions(gru_preds[idx], y_all[idx], m_all[idx], scales, horizons, channel_names),
        }

    p_agg = results["overall"]["persistence"]["aggregate_norm_l1"]
    cv_agg = results["overall"]["constant_velocity"]["aggregate_norm_l1"]
    g_agg = results["overall"]["gru_extrapolator"]["aggregate_norm_l1"]
    gate_pass = (g_agg < p_agg) and (g_agg < cv_agg)
    results["gate4_status"] = "PASS" if gate_pass else "FAIL"

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Stage 3 Gate 4 — Unseen-Scene Forecasting Evaluation",
        "",
        f"**Gate 4 Status:** **`{results['gate4_status']}`**  ",
        f"**Checkpoint:** `{args.ckpt}` (Epoch `{ckpt['epoch']}`)  ",
        f"**Unseen Scenes:** `{', '.join(eval_scenes)}` (`{len(windows)}` windows, `32` steps @ stride `6` = `7.44 s` at `25` FPS)  ",
        "",
        "## Aggregate Normalized L1 Comparison (Lower is Better)",
        "",
        "| Model | Aggregate Norm L1 | 2.0s Norm L1 (`rho_norm` MAE) | 3.5s Norm L1 (`rho_norm` MAE) | 5.0s Norm L1 (`rho_norm` MAE) |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, key in [
        ("Constant-State Persistence", "persistence"),
        ("Constant-Velocity Advection", "constant_velocity"),
        ("CrowdTemporalExtrapolator (GRU)", "gru_extrapolator"),
    ]:
        r = results["overall"][key]
        h2 = r["horizons"]["2.0s"]
        h3 = r["horizons"]["3.5s"]
        h5 = r["horizons"]["5.0s"]
        lines.append(
            f"| {label} | `{r['aggregate_norm_l1']:.5f}` | `{h2['norm_l1_mean']:.5f}` (`{h2['channel_mae']['rho_norm']:.5f}`) | `{h3['norm_l1_mean']:.5f}` (`{h3['channel_mae']['rho_norm']:.5f}`) | `{h5['norm_l1_mean']:.5f}` (`{h5['channel_mae']['rho_norm']:.5f}`) |"
        )
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"gate4_status": results["gate4_status"], "persistence": p_agg, "constant_velocity": cv_agg, "gru": g_agg}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
