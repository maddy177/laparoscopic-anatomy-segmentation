import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.sweep_stats import aggregate

def test_aggregate_on_a_tiny_hand_made_case():
    names = ["a", "b", "c"]
    organs = [0, 1, 2, 0]                       # labelled organ of each of 4 images
    flags = [[1, 0, 0],                         # image 0: only a visible
             [0, 1, 1],                         # image 1: b and c visible
             [0, 0, 1],                         # image 2: only c visible
             [0, 0, 0]]                         # image 3: labelled organ a NOT flagged -> flags untrusted
    iou = {0.5: [0.8, 0.4, 0.6, 0.2]}
    area = {0.5: [[5.0, 0.5, 0.0],              # image 0: paints b (flag absent) -> false alarm for b
                  [0.0, 3.0, 0.0],              # image 1
                  [0.0, 2.0, 4.0],              # image 2: paints b (flag absent) -> false alarm for b
                  [9.0, 9.0, 9.0]]}             # image 3: ignored for false alarms
    df = aggregate("m", [0.5], iou, area, organs, flags, names).set_index("organ")
    assert abs(df.loc["a", "mean_iou"] - 0.5) < 1e-9          # images 0 and 3: (0.8 + 0.2) / 2
    assert df.loc["a", "n_labelled"] == 2
    assert df.loc["b", "n_absent"] == 2                        # images 0 and 2 (image 3 dropped)
    assert abs(df.loc["b", "false_alarm_pct"] - 100.0) < 1e-9  # both paint b above 0.1%
    assert df.loc["c", "n_absent"] == 1                        # only image 0 (1 and 2 have c visible or labelled)
    assert df.loc["c", "false_alarm_pct"] == 0.0

def test_painted_nothing_counts_labelled_images_with_zero_predicted_area():
    names = ["a", "b"]
    organs = [0, 0, 0, 1]                       # three images labelled a, one labelled b
    flags = [[1, 0], [1, 0], [1, 0], [0, 1]]
    iou = {0.5: [0.5, 0.0, 0.0, 0.7]}
    area = {0.5: [[3.0, 0.0],                   # image 0: a painted
                  [0.0, 0.0],                   # image 1: a painted nothing
                  [0.0, 1.0],                   # image 2: a painted nothing
                  [0.0, 2.0]]}                  # image 3: b painted
    df = aggregate("m", [0.5], iou, area, organs, flags, names).set_index("organ")
    assert abs(df.loc["a", "painted_nothing_pct"] - 200 / 3) < 1e-9
    assert df.loc["b", "painted_nothing_pct"] == 0.0
