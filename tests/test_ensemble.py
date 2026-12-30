import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

def test_mean_probs_is_the_plain_average():
    torch = pytest.importorskip("torch")
    from src.ensemble_sweep import mean_probs
    a = torch.tensor([[0.0, 1.0], [0.5, 0.5]])
    b = torch.tensor([[1.0, 1.0], [0.1, 0.9]])
    out = mean_probs([a, b])
    assert torch.allclose(out, torch.tensor([[0.5, 1.0], [0.3, 0.7]]))
