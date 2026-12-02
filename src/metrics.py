"""Metrics. IoU (intersection over union): overlap area / combined area, 1.0 is perfect."""
import torch
import torch.nn.functional as F


def image_ious(logits, mask, organ_idx, threshold=0.5):
    """Per-image IoU for the labelled organ's channel only.
    logits: (B, C, h, w); mask: (B, 1, H, W) of 0/1; organ_idx: (B,) long."""
    logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    b = torch.arange(logits.shape[0], device=logits.device)
    pred = torch.sigmoid(logits[b, organ_idx]) > threshold
    truth = mask[:, 0] > 0.5
    inter = (pred & truth).sum((1, 2)).float()
    union = (pred | truth).sum((1, 2)).float().clamp(min=1)
    return inter / union                                  # (B,)


def per_organ_mean(ious, organ_idx, n_organs=11):
    """Average the per-image IoUs organ by organ. Returns {organ_index: mean IoU},
    only for organs that appear. Same averaging as the baselines (0.083 whole-frame)."""
    out = {}
    for k in range(n_organs):
        sel = organ_idx == k
        if sel.any():
            out[k] = ious[sel].mean().item()
    return out
