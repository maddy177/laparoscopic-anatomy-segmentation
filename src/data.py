"""Loading the frozen split and checking it for leakage."""
import json
from pathlib import Path

SPLIT_FILE = Path(__file__).resolve().parent.parent / "splits" / "dsad_split_v1.json"

def load_split(path=SPLIT_FILE):
    """Return {'train': [...], 'validation': [...], 'test': [...]} of surgery ids."""
    with open(path) as f:
        return json.load(f)["surgeries"]

def assert_no_leakage(split):
    """A surgery may appear in exactly one split; raises AssertionError otherwise."""
    names = list(split)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(split[a]) & set(split[b])
            assert not overlap, f"LEAK: {sorted(overlap)} in both {a} and {b}"
