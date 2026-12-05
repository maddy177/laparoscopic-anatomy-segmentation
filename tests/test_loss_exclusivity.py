import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.losses import masked_organ_loss

def _setup():
    torch.manual_seed(0)
    logits = torch.randn(2, 11, 16, 20)
    mask = (torch.rand(2, 1, 16, 20) > 0.7).float()
    organ = torch.tensor([3, 7])
    return logits, mask, organ

def test_exclusivity_scores_other_channels_only_inside_the_mask():
    logits, mask, organ = _setup()
    base = masked_organ_loss(logits, mask, organ, excl_weight=1.0)
    outside = logits.clone()
    for i in range(2):
        for c in range(11):
            if c != organ[i]:
                outside[i, c][mask[i, 0] == 0] += 100.0       # wreck other channels OUTSIDE the mask
    assert torch.allclose(base, masked_organ_loss(outside, mask, organ, excl_weight=1.0))
    inside = logits.clone()
    for i in range(2):
        for c in range(11):
            if c != organ[i]:
                inside[i, c][mask[i, 0] > 0] += 5.0           # raise them INSIDE the mask
    assert masked_organ_loss(inside, mask, organ, excl_weight=1.0) > base

def test_exclusivity_off_changes_nothing():
    logits, mask, organ = _setup()
    assert torch.allclose(masked_organ_loss(logits, mask, organ),
                          masked_organ_loss(logits, mask, organ, excl_weight=0.0))

def test_perfect_prediction_still_tiny_with_exclusivity():
    logits, mask, organ = _setup()
    perfect = torch.full_like(logits, -20.0)                  # other channels say 'nothing'
    for i in range(2):
        perfect[i, organ[i]] = torch.where(mask[i, 0] > 0, 20.0, -20.0)
    assert masked_organ_loss(perfect, mask, organ, excl_weight=1.0) < 0.01
