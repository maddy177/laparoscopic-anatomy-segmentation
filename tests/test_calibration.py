import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from src.calibration import EDGES, NB, new_state, accumulate, to_frame

def test_counts_split_by_truth_and_flags():
    n_org, H, W = 3, 4, 5
    idx = np.zeros((n_org, H, W), np.uint8)
    idx[0, :2] = 7                                   # labelled organ 0: top two rows land in bin 7
    truth = np.zeros((H, W), bool); truth[:1] = True   # only the top row is truly organ 0
    flags = np.array([True, False, True])            # organ 1 is flagged absent
    st = new_state(n_org)
    accumulate(st, idx, truth, 0, flags)
    assert st["pos"][0, 7] == W                      # the top row
    assert st["neg"][0, 7] == W                      # the second row is in the bin but not truly the organ
    assert st["pos"][0].sum() + st["neg"][0].sum() == H * W
    assert st["absent"][1].sum() == H * W and st["n_abs"][1] == 1
    assert st["absent"][2].sum() == 0 and st["absent"][0].sum() == 0   # present organs and the labelled one are not counted as absent

def test_to_frame_has_one_row_per_organ_and_bin():
    st = new_state(2)
    df = to_frame(st, ["a", "b"], "x")
    assert len(df) == 2 * NB and set(df.columns) >= {"organ", "bin_lo", "bin_hi", "pos_px", "neg_px", "absent_px"}

def test_bucketize_matches_the_edges():
    torch = pytest.importorskip("torch")
    p = torch.tensor([0.0, 0.019, 0.02, 0.19, 0.2, 0.49, 0.5, 0.989, 0.99, 1.0])
    edges32 = torch.tensor(EDGES[1:-1])                  # the code compares float32 with float32
    got = torch.bucketize(p, edges32, right=True).numpy()
    want = np.searchsorted(edges32.numpy(), p.numpy(), side="right")
    assert (got == want).all() and got.min() >= 0 and got.max() <= NB - 1
