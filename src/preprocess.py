"""Shared image clean-up used by training and by every evaluation script."""
import numpy as np


def blank_rows_from(img, row):
    """img: (H, W, 3) array. Sets every row from `row` downwards to 0 (black); row=None leaves the
    image unchanged. Used to hide the on-screen strip at the bottom of the frame, which starts at
    about row 481 of 512. Returns a copy."""
    if row is None:
        return img
    out = img.copy()
    out[row:] = 0
    return out
