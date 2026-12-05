"""Masked loss: only information we actually know is scored."""
import torch
import torch.nn.functional as F


def masked_organ_loss(logits, mask, organ_idx, dice_weight=1.0, excl_weight=0.0):
    """logits: (B, C, h, w) any size; mask: (B, 1, H, W) of 0/1 for the ONE labelled organ;
    organ_idx: (B,) long.
    Always: BCE + Dice on the labelled organ's channel.
    If excl_weight > 0: also push every OTHER channel towards 0 inside the labelled region
    (a pixel annotated as organ X is not another organ). Other channels outside that region
    stay unscored, because their truth there is unknown."""
    logits = F.interpolate(logits, size=mask.shape[-2:], mode="bilinear", align_corners=False)
    b = torch.arange(logits.shape[0], device=logits.device)
    chosen = logits[b, organ_idx]                    # (B, H, W): the labelled organ's channel
    target = mask[:, 0]
    bce = F.binary_cross_entropy_with_logits(chosen, target)
    p = torch.sigmoid(chosen)
    inter = (p * target).sum(dim=(1, 2))
    denom = p.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = 1 - (2 * inter + 1) / (denom + 1)         # +1 avoids dividing by zero
    loss = bce + dice_weight * dice.mean()

    if excl_weight > 0:
        other = torch.ones(logits.shape[:2], dtype=torch.bool, device=logits.device)
        other[b, organ_idx] = False                                  # (B, C): the 10 other channels
        region = (target > 0.5)[:, None] & other[:, :, None, None]   # (B, C, H, W)
        neg = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none")
        loss = loss + excl_weight * (neg * region).sum() / region.sum().clamp(min=1)
    return loss
