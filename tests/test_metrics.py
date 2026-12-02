import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.metrics import image_ious, per_organ_mean

def _logits(pred, organ, n=11):
    lg = torch.full((1, n, *pred.shape), -20.0)           # every channel says "no organ"
    lg[0, organ] = torch.where(pred, 20.0, -20.0)         # the labelled channel follows pred
    return lg

def _mask(truth):
    return truth.float()[None, None]

def test_perfect_prediction_is_one():
    t = torch.zeros(8, 8, dtype=torch.bool); t[2:6, 2:6] = True
    assert image_ious(_logits(t, 3), _mask(t), torch.tensor([3])).item() == 1.0

def test_predicting_nothing_is_zero():
    t = torch.zeros(8, 8, dtype=torch.bool); t[2:6, 2:6] = True
    nothing = torch.zeros_like(t)
    assert image_ious(_logits(nothing, 3), _mask(t), torch.tensor([3])).item() == 0.0

def test_partial_overlap_is_one_third():
    t = torch.zeros(8, 8, dtype=torch.bool); t[0, 0:4] = True      # 4 true pixels
    p = torch.zeros_like(t); p[0, 0:2] = True; p[1, 0:2] = True    # 2 right, 2 wrong
    # overlap 2, combined area 6 -> 1/3
    assert abs(image_ious(_logits(p, 3), _mask(t), torch.tensor([3])).item() - 1/3) < 1e-6

def test_per_organ_mean_groups_by_organ():
    ious = torch.tensor([1.0, 0.5, 0.2])
    organs = torch.tensor([0, 0, 4])
    r = per_organ_mean(ious, organs)
    assert abs(r[0] - 0.75) < 1e-6 and abs(r[4] - 0.2) < 1e-6 and set(r) == {0, 4}
