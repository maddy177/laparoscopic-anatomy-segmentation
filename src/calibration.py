"""How trustworthy are the model's confidence values? (VALIDATION split only.)

For every organ, pixels are sorted into probability bins. Two things are counted per bin:
- on images labelled for that organ: how many pixels truly belong to it (pos) and how many do not (neg);
- on images whose weak flag says the organ is absent: how many pixels the model still gives that
  probability (absent).
From these, the notebook can show what a middle band of confidence ("unsure") is worth.
Run from the repo root:
  python -m src.calibration --ckpt last.pt --shards DIR --name run005 --out calibration_run005.csv
"""
import argparse, glob

import numpy as np
import pandas as pd

EDGES = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]
NB = len(EDGES) - 1


def new_state(n_org):
    return {"pos": np.zeros((n_org, NB), np.int64), "neg": np.zeros((n_org, NB), np.int64),
            "absent": np.zeros((n_org, NB), np.int64),
            "n_lab": np.zeros(n_org, np.int64), "n_abs": np.zeros(n_org, np.int64)}


def accumulate(state, idx, truth, k, flags):
    """idx: (n_org, H, W) uint8, the probability bin of every pixel of every organ's map.
    truth: (H, W) bool mask of the labelled organ k. flags: (n_org,) bool weak presence flags."""
    own = idx[k]
    state["pos"][k] += np.bincount(own[truth], minlength=NB)
    state["neg"][k] += np.bincount(own[~truth], minlength=NB)
    state["n_lab"][k] += 1
    for j in range(idx.shape[0]):
        if j != k and not flags[j]:                      # the flag says organ j is absent in this picture
            state["absent"][j] += np.bincount(idx[j].ravel(), minlength=NB)
            state["n_abs"][j] += 1


def to_frame(state, organs, name):
    rows = []
    for k, o in enumerate(organs):
        for b in range(NB):
            rows.append({"model": name, "organ": o, "bin_lo": EDGES[b], "bin_hi": EDGES[b + 1],
                         "pos_px": int(state["pos"][k, b]), "neg_px": int(state["neg"][k, b]),
                         "absent_px": int(state["absent"][k, b]),
                         "n_labelled_imgs": int(state["n_lab"][k]), "n_absent_imgs": int(state["n_abs"][k])})
    return pd.DataFrame(rows)


def main():
    import torch
    import torch.nn.functional as F
    import pyarrow.parquet as pq
    from transformers import SegformerForSemanticSegmentation
    from src.dataset import ORGANS, ORGAN_TO_IDX
    from src.eval_table import COLS, decode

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
    model = SegformerForSemanticSegmentation.from_pretrained(ck["config"]["pretrained"], num_labels=len(ORGANS))
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    blank = ck["config"].get("blank_from_row")
    print(args.name, "- checkpoint from epoch", ck["epoch"], "| blank_from_row:", blank)
    inner = torch.tensor(EDGES[1:-1], device=dev)

    files = sorted(glob.glob(f"{args.shards}/validation_*.parquet"))          # validation only
    assert files, "no validation shards found"
    state = new_state(len(ORGANS))
    for fi, f in enumerate(files):
        rows = pq.read_table(f, columns=COLS).to_pylist()
        for s in range(0, len(rows), args.batch_size):
            chunk = rows[s:s + args.batch_size]
            xs, ms = zip(*[decode(r, blank) for r in chunk])
            x, m = torch.stack(xs).to(dev), torch.stack(ms).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                logits = model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=m.shape[-2:], mode="bilinear", align_corners=False)
            idx = torch.bucketize(torch.sigmoid(logits), inner, right=True).to(torch.uint8).cpu().numpy()
            truth = (m > 0.5).cpu().numpy()
            for i, r in enumerate(chunk):
                accumulate(state, idx[i], truth[i], ORGAN_TO_IDX[r["organ"]], np.array([bool(r[o]) for o in ORGANS]))
        print(f"shard {fi + 1}/{len(files)} done", flush=True)
    to_frame(state, ORGANS, args.name).to_csv(args.out, index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
