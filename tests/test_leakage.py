import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # lets tests import src/

import pytest
from src.data import load_split, assert_no_leakage

def test_real_split_has_no_leakage():
    assert_no_leakage(load_split())

def test_split_sizes():
    s = load_split()
    assert (len(s["train"]), len(s["validation"]), len(s["test"])) == (21, 3, 8)

def test_detects_a_planted_leak():
    bad = {"train": ["01", "02"], "validation": ["02"], "test": ["03"]}
    with pytest.raises(AssertionError):
        assert_no_leakage(bad)
