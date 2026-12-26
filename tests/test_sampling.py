import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.sampling import make_weights, expected_share, row_organs

def test_weights_default_to_one_and_apply_by_organ():
    organs = ["a", "b", "a", "c"]
    assert make_weights(organs, {"b": 3.0}) == [1.0, 3.0, 1.0, 1.0]

def test_a_misspelt_organ_name_is_an_error():
    try:
        make_weights(["a", "b"], {"ureterr": 3.0})
    except ValueError as e:
        assert "ureterr" in str(e)
    else:
        raise AssertionError("a name that matches no row should raise")

def test_expected_share_moves_towards_the_weighted_organ():
    organs = ["a"] * 90 + ["b"] * 10
    share = expected_share(organs, make_weights(organs, {"b": 3.0}))
    assert abs(sum(share.values()) - 1.0) < 1e-9
    assert abs(share["b"] - 30 / 120) < 1e-9          # 10 rows x weight 3 = 30 out of 90 + 30

def test_row_organs_works_for_a_dataset_and_for_a_subset_of_it():
    class Base:
        rows = [{"organ": "x"}, {"organ": "y"}, {"organ": "z"}]
    class Sub:
        dataset = Base()
        indices = [2, 0]
    assert row_organs(Base()) == ["x", "y", "z"]
    assert row_organs(Sub()) == ["z", "x"]
