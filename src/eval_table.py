"""Run a checkpoint over the VALIDATION (or train) split and write one table row per image.

The test split is deliberately not allowed here: it stays locked until the final evaluation.
Each row: the labelled organ, its IoU, its true area, the predicted area (% of the frame) of
ALL 11 organ channels, and the 11 weak presence flags. The preprocessing (for example blanking
the on-screen strip) is read from the checkpoint's own config, so it always matches training.
Run from the repo root:
  python -m src.eval_table --ckpt last.pt --shards DIR --out table.csv
"""
import argparse, glob, io

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation

from src.dataset import ORGANS, ORGAN_TO_IDX, MEAN, STD
from src.preprocess import blank_rows_from

COLS = ["surgery_id", "frame_id", "organ", "image", "mask"] + ORGANS


def decode(row, blank_from_row=None):
    """Same preprocessing as src/dataset.py: normalised photo, hard mask at soft >= 0.5."""
    img = np.asarray(Image.open(io.BytesIO(row["image"])).convert("RGB"), dtype=np.float32) / 255.0
    img = blank_rows_from(img, blank_from_row)
    img = (img - MEAN) / STD
    soft = np.asarray(Image.open(io.BytesIO(row["mask"])), dtype=np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy((soft >= 0.5).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--split", choices=["validation", "train"], default="validation")  # never test
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "this script expects a GPU session"
    dev = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu")
    blank = ck["config"].get("blank_from_row")
    model = SegformerForSemanticSegmentation.from_pretrained(
        ck["config"]["pretrained"], num_labels=len(ORGANS))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    print("checkpoint from epoch", ck["epoch"], "| blank_from_row:", blank)

    files = sorted(glob.glob(f"{args.shards}/{args.split}_*.parquet"))
    assert files, f"no shards for split '{args.split}' in {args.shards}"
    records = []
    for fi, f in enumerate(files):
        rows = pq.read_table(f, columns=COLS).to_pylist()
        for s in range(0, len(rows), args.batch_size):
            chunk = rows[s:s + args.batch_size]
            xs, ms = zip(*[decode(r, blank) for r in chunk])
            x, m = torch.stack(xs).to(dev), torch.stack(ms).to(dev)            # m: (B, H, W)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                logits = model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=m.shape[-2:], mode="bilinear", align_corners=False)
            pred = torch.sigmoid(logits) > 0.5                                  # (B, 11, H, W)
            pred_area = pred.float().mean((2, 3)).cpu().numpy() * 100           # (B, 11), percent
            for i, r in enumerate(chunk):
                k = ORGAN_TO_IDX[r["organ"]]
                p, t = pred[i, k], m[i] > 0.5
                inter, union = (p & t).sum().item(), (p | t).sum().item()
                rec = {"surgery_id": str(r["surgery_id"]), "frame_id": str(r["frame_id"]),
                       "organ": r["organ"], "true_area_pct": t.float().mean().item() * 100,
                       "iou": inter / max(union, 1)}
                rec.update({f"pred_{o}": float(pred_area[i, j]) for j, o in enumerate(ORGANS)})
                rec.update({f"flag_{o}": bool(r[o]) for o in ORGANS})
                records.append(rec)
        print(f"shard {fi + 1}/{len(files)} done", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(args.out, index=False)
    print("rows:", len(df))
    print("mean IoU per organ, then averaged over organs:", round(df.groupby("organ").iou.mean().mean(), 4))


if __name__ == "__main__":
    main()
