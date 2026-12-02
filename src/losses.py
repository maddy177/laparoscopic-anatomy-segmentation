"""Masked loss: only the labelled organ's channel is scored."""
import torch
import torch.nn.functional as F


def masked_organ_loss(logits, mask, organ_idx, dice_weight=1.0):
    """logits: (B, C, h, w) any size; mask: (B, 1, H, W) of 0/1 for the ONE labelled organ;
    organ_idx: (B,) long. Other channels are ignored (their truth is unknown)."""
    logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    b = torch.arange(logits.shape[0], device=logits.device)
    chosen = logits[b, organ_idx]                    # (B, H, W): the labelled organ's channel
    target = mask[:, 0]
    bce = F.binary_cross_entropy_with_logits(chosen, target)
    p = torch.sigmoid(chosen)
    inter = (p * target).sum(dim=(1, 2))
    denom = p.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = 1 - (2 * inter + 1) / (denom + 1)         # +1 avoids dividing by zero
    return bce + dice_weight * dice.mean()
