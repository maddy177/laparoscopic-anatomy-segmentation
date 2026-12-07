import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import absent_vector

def test_unflagged_organs_become_absent_when_flags_are_trusted():
    flags = [True, False, True] + [False] * 8       # labelled organ is index 0, also visible: index 2
    assert absent_vector(flags, 0).tolist() == [False, True, False] + [True] * 8

def test_flags_are_ignored_when_the_labelled_organ_is_not_flagged():
    flags = [False] * 11                            # contradicts the mask, so trust nothing
    assert not absent_vector(flags, 4).any()
