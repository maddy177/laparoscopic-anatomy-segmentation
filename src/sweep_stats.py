"""Pure numpy/pandas helpers for the threshold sweep (no torch, so they are easy to test)."""
import numpy as np
import pandas as pd


def aggregate(model, thresholds, iou_by_thr, area_by_thr, organs, flags, organ_names, fa_cut=0.1):
    """One row per (threshold, organ).
    iou_by_thr[t]:  (N,)   IoU of the labelled organ in each image at threshold t
    area_by_thr[t]: (N, K) predicted area (% of the frame) of every organ channel at threshold t
    organs: (N,) index of the labelled organ; flags: (N, K) weak presence flags (bool)
    False alarm = channel k paints more than fa_cut % of the frame on an image whose flag says
    organ k is absent. Images whose own labelled organ is not flagged visible are dropped from the
    false-alarm count (their flags contradict their mask).
    painted_nothing_pct = share of images labelled for organ k where channel k paints no pixel at all."""
    organs = np.asarray(organs)
    flags = np.asarray(flags, dtype=bool)
    own_ok = flags[np.arange(len(organs)), organs]
    rows = []
    for t in thresholds:
        iou = np.asarray(iou_by_thr[t])
        area = np.asarray(area_by_thr[t])
        for k, name in enumerate(organ_names):
            labelled = organs == k
            absent = (~flags[:, k]) & (organs != k) & own_ok
            rows.append({
                "model": model, "threshold": t, "organ": name,
                "mean_iou": float(iou[labelled].mean()) if labelled.any() else float("nan"),
                "n_labelled": int(labelled.sum()),
                "painted_nothing_pct": float((area[labelled, k] == 0).mean() * 100) if labelled.any() else float("nan"),
                "false_alarm_pct": float((area[absent, k] > fa_cut).mean() * 100) if absent.any() else float("nan"),
                "n_absent": int(absent.sum()),
            })
    return pd.DataFrame(rows)
