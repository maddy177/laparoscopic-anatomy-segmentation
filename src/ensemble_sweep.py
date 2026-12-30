"""Threshold sweep for an ENSEMBLE of checkpoints (VALIDATION split only).

The probability maps of the models are averaged, then scored exactly as in threshold_sweep.py.
Run from the repo root:
  python -m src.ensemble_sweep --ckpts a.pt b.pt --shards DIR --name ens --out sweep_ens.csv
"""
import argparse, glob

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

from src.dataset import ORGANS, ORGAN_TO_IDX
from src.eval_table import COLS, decode
from src.sweep_stats import aggregate
from src.threshold_sweep import THRS


def mean_probs(prob_list):
    """Average a list of equally shaped probability tensors."""
    return torch.stack(list(prob_list)).mean(dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "this script expects a GPU session"
    dev = torch.device("cuda")
    models, blanks = [], []
    for p in args.ckpts:
        ck = torch.load(p, map_location="cpu")
        m = SegformerForSemanticSegmentation.from_pretrained(ck["config"]["pretrained"], num_labels=len(ORGANS))
        m.load_state_dict(ck["model"])
        models.append(m.to(dev).eval())
        blanks.append(ck["config"].get("blank_from_row"))
        print(p, "- epoch", ck["epoch"], "| backbone", ck["config"]["pretrained"], "| blank_from_row", blanks[-1])
    assert len(set(blanks)) == 1, "the checkpoints were trained with different preprocessing"
    blank = blanks[0]

    files = sorted(glob.glob(f"{args.shards}/validation_*.parquet"))          # validation only
    assert files, "no validation shards found"
    iou = {t: [] for t in THRS}
    area = {t: [] for t in THRS}
    organs, flags = [], []
    for fi, f in enumerate(files):
        rows = pq.read_table(f, columns=COLS).to_pylist()
        for s in range(0, len(rows), args.batch_size):
            chunk = rows[s:s + args.batch_size]
            xs, ms = zip(*[decode(r, blank) for r in chunk])
            x, m_ = torch.stack(xs).to(dev), torch.stack(ms).to(dev)
            probs_each = []
            for model in models:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    logits = model(pixel_values=x).logits
                logits = F.interpolate(logits.float(), size=m_.shape[-2:], mode="bilinear", align_corners=False)
                probs_each.append(torch.sigmoid(logits))
            probs = mean_probs(probs_each)                                      # (B, 11, H, W)
            idx = torch.tensor([ORGAN_TO_IDX[r["organ"]] for r in chunk], device=dev)
            b = torch.arange(len(chunk), device=dev)
            truth = m_ > 0.5
            for t in THRS:
                pred = probs > t
                p = pred[b, idx]
                inter = (p & truth).sum((1, 2)).float()
                union = (p | truth).sum((1, 2)).float().clamp(min=1)
                iou[t].append((inter / union).cpu().numpy())
                area[t].append(pred.float().mean((2, 3)).cpu().numpy() * 100)
            organs += idx.cpu().tolist()
            flags += [[bool(r[o]) for o in ORGANS] for r in chunk]
        print(f"shard {fi + 1}/{len(files)} done", flush=True)

    df = aggregate(args.name, THRS,
                   {t: np.concatenate(iou[t]) for t in THRS},
                   {t: np.concatenate(area[t]) for t in THRS},
                   np.array(organs), np.array(flags), ORGANS)
    df.to_csv(args.out, index=False)
    print(df.groupby("threshold")[["mean_iou", "false_alarm_pct", "painted_nothing_pct"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
