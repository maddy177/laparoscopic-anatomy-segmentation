import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.preprocess import blank_rows_from

def test_blank_rows_from_zeroes_only_the_bottom_and_leaves_the_input_alone():
    img = np.ones((6, 4, 3), dtype=np.float32)
    out = blank_rows_from(img, 4)
    assert out[:4].min() == 1.0 and out[4:].max() == 0.0     # rows 4 and 5 are black
    assert img.min() == 1.0                                   # the original is untouched

def test_none_leaves_the_image_unchanged():
    img = np.ones((6, 4, 3), dtype=np.float32)
    assert np.array_equal(blank_rows_from(img, None), img)
