import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.augment import photometric, geometric, augment

def _scene():
    img = np.zeros((64, 80, 3), dtype=np.float32)
    img[20:40, 30:50] = [0.8, 0.4, 0.3]                 # a coloured block
    mask = np.zeros((64, 80), dtype=np.float32)
    mask[20:40, 30:50] = 1.0                             # the mask covers exactly that block
    return img, mask

def test_identity_geometry_changes_nothing():
    img, mask = _scene()
    img2, mask2 = geometric(img, mask, 0.0, 1.0, 0.0, 0.0)
    assert np.array_equal(mask, mask2)
    assert np.abs(img - img2).max() < 0.01              # only 8-bit rounding

def test_shift_moves_photo_and_mask_together():
    img, mask = _scene()
    img2, mask2 = geometric(img, mask, 0.0, 1.0, 10.0, 0.0)   # 10 pixels to the right
    ys, xs = np.nonzero(mask2)
    assert xs.min() == 40 and xs.max() == 59 and ys.min() == 20 and ys.max() == 39
    assert img2[30, 45].max() > 0.3                      # the coloured block moved with the mask
    assert img2[30, 35].max() < 0.05                     # and left black behind

def test_rotation_keeps_the_mask_on_the_block():
    img, mask = _scene()
    img2, mask2 = geometric(img, mask, 8.0, 1.0, 0.0, 0.0)
    inside = (img2.max(axis=2) > 0.2)[mask2 > 0.5].mean()     # mask pixels that sit on coloured pixels
    assert inside > 0.9

def test_photometric_neutral_settings_change_nothing():
    img, _ = _scene()
    out = photometric(img, np.random.default_rng(0), 0.0, 0.0, 0.0, 0.0)
    assert np.allclose(out, img, atol=1e-6)

def test_photometric_stays_in_range():
    img, _ = _scene()
    out = photometric(img, np.random.default_rng(1), 0.5, 0.5, 0.5, 1.0)
    assert out.shape == img.shape and out.min() >= 0.0 and out.max() <= 1.0

def test_augment_skips_geometry_that_would_lose_the_organ():
    img, mask = _scene()
    cfg = {"geo_prob": 1.0, "rotate": 0.0, "scale": 0.0, "shift": 5.0, "keep_min_area": 0.6,
           "brightness": 0.0, "contrast": 0.0, "saturation": 0.0, "blur_prob": 0.0}
    img2, mask2, applied = augment(img, mask, np.random.default_rng(0), cfg)
    assert applied is False and np.array_equal(mask, mask2)   # shift of up to 5x the frame: organ lost

def test_augment_is_repeatable_with_the_same_seed():
    img, mask = _scene()
    cfg = {"geo_prob": 1.0, "rotate": 10.0, "scale": 0.1, "shift": 0.05}
    a = augment(img, mask, np.random.default_rng(7), cfg)
    b = augment(img, mask, np.random.default_rng(7), cfg)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])

def test_blank_rows_stay_black_after_augmentation():
    img, mask = _scene()
    img[:] = 0.5
    cfg = {"geo_prob": 0.0, "contrast": 0.5, "brightness": 0.2, "saturation": 0.2, "blur_prob": 0.0}
    img2, _, _ = augment(img, mask, np.random.default_rng(3), cfg, blank_from_row=50)
    assert img2[50:].max() == 0.0
