"""Threshold sweep for one checkpoint, VALIDATION split only (the test split is not allowed).

For each decision threshold: per-organ mean IoU on images labelled for that organ, the share of
those images where the organ is not painted at all, and the false-alarm rate on images whose weak
flag says the organ is absent. Writes one CSV.
Run from the repo root:
  python -m src.threshold_sweep --ckpt last.pt --shards DIR --name run001 --out sweep_run001.csv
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

THRS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "this script expects a GPU session"
    dev = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu")
    model = SegformerForSemanticSegmentation.from_pretrained(
        ck["config"]["pretrained"], num_labels=len(ORGANS))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    blank = ck["config"].get("blank_from_row")           # same preprocessing as in training
    print(args.name, "- checkpoint from epoch", ck["epoch"], "| blank_from_row:", blank)

    files = sorted(glob.glob(f"{args.shards}/validation_*.parquet"))      # validation only
    assert files, "no validation shards found"
    iou = {t: [] for t in THRS}
    area = {t: [] for t in THRS}
    organs, flags = [], []
    for fi, f in enumerate(files):
        rows = pq.read_table(f, columns=COLS).to_pylist()
        for s in range(0, len(rows), args.batch_size):
            chunk = rows[s:s + args.batch_size]
            xs, ms = zip(*[decode(r, blank) for r in chunk])
            x, m = torch.stack(xs).to(dev), torch.stack(ms).to(dev)            # m: (B, H, W)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                logits = model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=m.shape[-2:], mode="bilinear", align_corners=False)
            probs = torch.sigmoid(logits)                                       # (B, 11, H, W)
            idx = torch.tensor([ORGAN_TO_IDX[r["organ"]] for r in chunk], device=dev)
            b = torch.arange(len(chunk), device=dev)
            truth = m > 0.5
            for t in THRS:
                pred = probs > t
                p = pred[b, idx]                                                # labelled organ's channel
                inter = (p & truth).sum((1, 2)).float()
                union = (p | truth).sum((1, 2)).float().clamp(min=1)
                iou[t].append((inter / union).cpu().numpy())
                area[t].append(pred.float().mean((2, 3)).cpu().numpy() * 100)   # (B, 11) percent
            organs += idx.cpu().tolist()
            flags += [[bool(r[o]) for o in ORGANS] for r in chunk]
        print(f"shard {fi + 1}/{len(files)} done", flush=True)

    df = aggregate(args.name, THRS,
                   {t: np.concatenate(iou[t]) for t in THRS},
                   {t: np.concatenate(area[t]) for t in THRS},
                   np.array(organs), np.array(flags), ORGANS)
    df.to_csv(args.out, index=False)
    summary = df.groupby("threshold")[["mean_iou", "false_alarm_pct", "painted_nothing_pct"]].mean().round(3)
    print("\naverage over the 11 organs, by threshold:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
