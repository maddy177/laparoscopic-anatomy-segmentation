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

def test_other_channels_are_ignored():
    logits, mask, organ = _setup()
    base = masked_organ_loss(logits, mask, organ)
    changed = logits.clone()
    for i in range(2):
        for c in range(11):
            if c != organ[i]:
                changed[i, c] += 100.0                  # wreck every unlabelled channel
    assert torch.allclose(base, masked_organ_loss(changed, mask, organ))

def test_labelled_channel_matters():
    logits, mask, organ = _setup()
    changed = logits.clone()
    changed[0, 3] += 5.0
    assert not torch.allclose(masked_organ_loss(logits, mask, organ),
                              masked_organ_loss(changed, mask, organ))

def test_perfect_prediction_gives_tiny_loss():
    logits, mask, organ = _setup()
    perfect = torch.full_like(logits, -20.0)
    for i in range(2):
        perfect[i, organ[i]] = torch.where(mask[i, 0] > 0, 20.0, -20.0)
    assert masked_organ_loss(perfect, mask, organ) < 0.01
