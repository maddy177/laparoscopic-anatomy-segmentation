"""Sampling weights that show hard organs more often, keeping the epoch the same length."""
import numpy as np


def make_weights(organs, organ_weights):
    """organs: the organ name of every training row. organ_weights: dict organ -> weight (default 1.0).
    Returns one weight per row. A name that matches no row is an error, so a typo in the config is caught."""
    unknown = set(organ_weights) - set(organs)
    if unknown:
        raise ValueError(f"organ_weights names no row's organ: {sorted(unknown)}")
    return [float(organ_weights.get(o, 1.0)) for o in organs]


def expected_share(organs, weights):
    """Fraction of all draws each organ is expected to get with these weights."""
    w = np.asarray(weights, dtype=float)
    total = w.sum()
    out = {}
    for o, wi in zip(organs, w):
        out[o] = out.get(o, 0.0) + wi / total
    return out


def row_organs(ds):
    """Organ name of every row of a DSADMaster, or of a Subset of one, without decoding any image."""
    if hasattr(ds, "indices"):
        base = ds.dataset
        return [base.rows[i]["organ"] for i in ds.indices]
    return [r["organ"] for r in ds.rows]
