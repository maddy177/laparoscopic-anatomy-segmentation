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
    absent = torch.zeros(2, 11, dtype=torch.bool)
    absent[0, [0, 1]] = True                       # image 0: organs 0 and 1 flagged absent
    absent[1, 2] = True                            # image 1: organ 2 flagged absent
    return logits, mask, organ, absent

def test_absent_term_scores_flagged_channels_everywhere_and_nothing_else():
    logits, mask, organ, absent = _setup()
    base = masked_organ_loss(logits, mask, organ, absent=absent, absent_weight=1.0)
    ignored = logits.clone()                       # channels neither labelled nor flagged absent
    ignored[0, 5] += 100.0
    ignored[1, 4] += 100.0
    assert torch.allclose(base, masked_organ_loss(ignored, mask, organ, absent=absent, absent_weight=1.0))
    hit = logits.clone()                           # a flagged-absent channel must matter
    hit[0, 0] += 5.0
    assert masked_organ_loss(hit, mask, organ, absent=absent, absent_weight=1.0) > base

def test_absent_off_ignores_the_flags():
    logits, mask, organ, absent = _setup()
    assert torch.allclose(masked_organ_loss(logits, mask, organ),
                          masked_organ_loss(logits, mask, organ, absent=absent, absent_weight=0.0))

def test_perfect_prediction_still_tiny_with_both_terms():
    logits, mask, organ, absent = _setup()
    perfect = torch.full_like(logits, -20.0)
    for i in range(2):
        perfect[i, organ[i]] = torch.where(mask[i, 0] > 0, 20.0, -20.0)
    assert masked_organ_loss(perfect, mask, organ, excl_weight=1.0,
                             absent=absent, absent_weight=1.0) < 0.01
