import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BackboneFPN(nn.Module):
    """Lightweight Conv+FPN backbone (strides 4, 8, 16)."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32, fpn_channels: int = 128):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, c1, 3, stride=2, padding=1),
            ConvBNReLU(c1, c1, 3, stride=1, padding=1),
        )
        self.stage2 = nn.Sequential(ConvBNReLU(c1, c2, 3, stride=2, padding=1), ConvBNReLU(c2, c2))
        self.stage3 = nn.Sequential(ConvBNReLU(c2, c3, 3, stride=2, padding=1), ConvBNReLU(c3, c3))
        self.stage4 = nn.Sequential(ConvBNReLU(c3, c4, 3, stride=2, padding=1), ConvBNReLU(c4, c4))

        self.lat4 = nn.Conv2d(c4, fpn_channels, 1)
        self.lat3 = nn.Conv2d(c3, fpn_channels, 1)
        self.lat2 = nn.Conv2d(c2, fpn_channels, 1)

        self.smooth3 = ConvBNReLU(fpn_channels, fpn_channels, 3, padding=1)
        self.smooth2 = ConvBNReLU(fpn_channels, fpn_channels, 3, padding=1)
        self.fpn_channels = fpn_channels

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c1 = self.stem(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)

        p4 = self.lat4(c4)
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        return {"p2": p2, "p3": p3, "p4": p4}


class CrowdFluxBackboneFPN(nn.Module):
    """Configurable Stage 1 backbone + FPN + density/scale heads (supports custom_cnn or convnext_tiny)."""

    def __init__(
        self,
        backbone_name: str = "custom_cnn",
        pretrained: bool = False,
        fpn_dim: int = 128,
        dropout2d: float = 0.15,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.fpn_dim = fpn_dim
        self.pretrained_loaded = False
        self.weight_id = "scratch"

        if backbone_name == "convnext_tiny":
            if pretrained:
                weights = tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
                cnx = tv_models.convnext_tiny(weights=weights)
                self.pretrained_loaded = True
                self.weight_id = "ConvNeXt_Tiny_Weights.IMAGENET1K_V1"
            else:
                cnx = tv_models.convnext_tiny(weights=None)
            self.features = cnx.features
            self.lat2 = nn.Conv2d(96, fpn_dim, 1)
            self.lat3 = nn.Conv2d(192, fpn_dim, 1)
            self.lat4 = nn.Conv2d(384, fpn_dim, 1)
            self.lat5 = nn.Conv2d(768, fpn_dim, 1)
            self.smooth4 = ConvBNReLU(fpn_dim, fpn_dim, 3, padding=1)
            self.smooth3 = ConvBNReLU(fpn_dim, fpn_dim, 3, padding=1)
            self.smooth2 = ConvBNReLU(fpn_dim, fpn_dim, 3, padding=1)
        elif backbone_name == "custom_cnn":
            self.backbone = BackboneFPN(3, 32, fpn_dim)
        else:
            raise ValueError(f"Unsupported backbone_name: {backbone_name}")

        self.density_head = nn.Sequential(
            nn.Conv2d(fpn_dim, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout2d),
            nn.Conv2d(64, 1, 1),
            nn.Softplus(beta=1.0),
        )
        self.scale_head = nn.Sequential(
            nn.Conv2d(fpn_dim, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout2d),
            nn.Conv2d(64, 1, 1),
            nn.Softplus(beta=1.0),
        )
        nn.init.constant_(self.density_head[3].bias, -4.0)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.backbone_name == "convnext_tiny":
            c2 = self.features[1](self.features[0](x))
            c3 = self.features[3](self.features[2](c2))
            c4 = self.features[5](self.features[4](c3))
            c5 = self.features[7](self.features[6](c4))
            p5 = self.lat5(c5)
            p4 = self.smooth4(self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
            p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
            p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
            return {"p2": p2, "p3": p3, "p4": p4}
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.forward_features(x)
        p2 = feats["p2"]
        d_low = self.density_head(p2)
        s_low = self.scale_head(p2)
        density = F.interpolate(d_low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        area_ratio = (d_low.shape[-2] * d_low.shape[-1]) / float(x.shape[-2] * x.shape[-1])
        density = density * area_ratio
        scale_map = F.interpolate(s_low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"density": density, "scale_map": scale_map, "p2": p2}


def resize_density_preserve_mass(dmap: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    if dmap.shape[-2:] == target_hw:
        return dmap
    orig_mass = dmap.sum(dim=(-2, -1), keepdim=True)
    resized = F.interpolate(dmap, size=target_hw, mode="bilinear", align_corners=False)
    new_mass = resized.sum(dim=(-2, -1), keepdim=True)
    scale = torch.where(new_mass > 1e-8, orig_mass / torch.clamp(new_mass, min=1e-8), torch.ones_like(new_mass))
    return resized * scale


def exact_patch_sums(tensor: torch.Tensor, grid_size: int) -> torch.Tensor:
    b, c, h, w = tensor.shape
    if h < grid_size or w < grid_size:
        raise ValueError(f"Spatial size ({h}, {w}) is smaller than grid_size={grid_size}")
    row_bounds = [round(i * h / grid_size) for i in range(grid_size + 1)]
    col_bounds = [round(j * w / grid_size) for j in range(grid_size + 1)]
    rows = []
    for i in range(grid_size):
        r0, r1 = row_bounds[i], row_bounds[i + 1]
        cols = []
        for j in range(grid_size):
            c0, c1 = col_bounds[j], col_bounds[j + 1]
            cols.append(tensor[:, :, r0:r1, c0:c1].sum(dim=(-2, -1)))
        rows.append(torch.stack(cols, dim=-1))
    return torch.stack(rows, dim=-2)


def compute_scale_smoothness(scale_map: torch.Tensor) -> torch.Tensor:
    _, _, h, w = scale_map.shape
    loss = scale_map.new_zeros(())
    if w >= 2:
        dx = scale_map[:, :, :, 1:] - scale_map[:, :, :, :-1]
        loss = loss + dx.abs().mean()
    if h >= 3:
        dy = scale_map[:, :, 1:, :] - scale_map[:, :, :-1, :]
        d2y = dy[:, :, 1:, :] - dy[:, :, :-1, :]
        loss = loss + d2y.abs().mean()
    return loss


def compute_stage1_losses(
    pred_density: torch.Tensor,
    gt_density: torch.Tensor,
    pred_scale_map: torch.Tensor | None = None,
    gt_scale_map: torch.Tensor | None = None,
    scale_valid_mask: torch.Tensor | None = None,
    patch_grids: tuple[int, ...] = (8, 16, 32),
    count_weight: float = 1.0,
    patch_weight: float = 1.5,
    scale_weight: float = 2.5,
    scale_smooth_weight: float = 0.5,
    count_norm_const: float = 10.0,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    pred_f = pred_density.float()
    gt_f = resize_density_preserve_mass(gt_density.float(), pred_f.shape[-2:])

    pred_count = pred_f.sum(dim=(1, 2, 3))
    gt_count = gt_f.sum(dim=(1, 2, 3))
    count_loss = ((pred_count - gt_count).abs() / (gt_count + count_norm_const)).mean()

    patch_losses = []
    for g in patch_grids:
        p_pred = exact_patch_sums(pred_f, g)
        p_gt = exact_patch_sums(gt_f, g)
        patch_losses.append(F.smooth_l1_loss(p_pred, p_gt))
    patch_loss = torch.stack(patch_losses).mean() if patch_losses else pred_f.new_zeros(())

    scale_loss = pred_f.new_zeros(())
    smooth_loss = pred_f.new_zeros(())
    if (
        pred_scale_map is not None
        and gt_scale_map is not None
        and scale_valid_mask is not None
    ):
        s_pred = pred_scale_map.float()
        s_gt = gt_scale_map.float()
        m = scale_valid_mask.float()
        if s_gt.shape[-2:] != s_pred.shape[-2:]:
            s_gt = F.interpolate(s_gt, size=s_pred.shape[-2:], mode="nearest")
            m = F.interpolate(m, size=s_pred.shape[-2:], mode="nearest")
        valid_sum = m.sum()
        if float(valid_sum.item()) > 0.0:
            diff = (torch.log(torch.clamp(s_pred, min=eps)) - torch.log(torch.clamp(s_gt, min=eps))).abs()
            scale_loss = (m * diff).sum() / (valid_sum + eps)
            smooth_loss = compute_scale_smoothness(s_pred)

    total_loss = (
        count_weight * count_loss
        + patch_weight * patch_loss
        + scale_weight * scale_loss
        + scale_smooth_weight * smooth_loss
    )
    return {
        "total_loss": total_loss,
        "count_loss": count_loss,
        "patch_loss": patch_loss,
        "scale_loss": scale_loss,
        "smooth_loss": smooth_loss,
    }
