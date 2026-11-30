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
def test_exact_split_membership():
    s = load_split()
    assert s["train"] == ["01", "04", "05", "06", "08", "09", "10", "12", "15", "16",
                          "17", "19", "22", "23", "24", "25", "27", "28", "29", "30", "31"]
    assert s["validation"] == ["03", "21", "26"]
    assert s["test"] == ["02", "07", "11", "13", "14", "18", "20", "32"]
