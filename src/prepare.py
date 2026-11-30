"""Build a 640x512 master copy of DSAD single_organ as small parquet shards.

Photos: shrunk 2x with a box filter, stored as JPEG (quality 95).
Masks:  shrunk 2x with a box filter, stored as 8-bit PNG 'soft masks'
        (0..255 = share of the original 2x2 block that was covered).
Resumable: a shard that already exists is skipped.
"""
import argparse, io, time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from huggingface_hub import HfFileSystem

W, H = 640, 512
SPLITS = ["train", "validation", "test"]
META = ["surgery_id", "frame_id", "organ"]
FLAGS = ["abdominal_wall", "colon", "inferior_mesenteric_artery", "intestinal_veins",
         "liver", "pancreas", "small_intestine", "spleen", "stomach", "ureter",
         "uterus", "vesicular_glands"]          # weak presence flags (imperfect!)


def shrink_image(raw):
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    assert im.size == (1280, 1024), im.size
    out = io.BytesIO()
    im.resize((W, H), Image.BOX).save(out, format="JPEG", quality=95)
    return out.getvalue()


def shrink_mask(raw):
    m = np.array(Image.open(io.BytesIO(raw)).convert("L")) > 127      # organ pixels
    assert m.shape == (1024, 1280), m.shape
    soft = Image.fromarray((m * 255).astype("uint8")).resize((W, H), Image.BOX)
    out = io.BytesIO()
    soft.save(out, format="PNG")
    return out.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-groups", type=int, default=0, help="0 = everything")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    t0, done_rows = time.time(), 0

    for split in SPLITS:
        pf = pq.ParquetFile(fs.open(f"datasets/nct-tso/dsad/single_organ/{split}.parquet", "rb"))
        n = pf.num_row_groups
        if args.limit_groups:
            n = min(n, args.limit_groups)
        for gi in range(n):
            shard = out / f"{split}_{gi:03d}.parquet"
            if shard.exists():
                continue                                    # resume support
            rows = pf.read_row_group(gi, columns=META + ["image", "mask"] + FLAGS).to_pylist()
            for r in rows:
                r["image"] = shrink_image(r["image"]["bytes"])
                r["mask"] = shrink_mask(r["mask"]["bytes"])
                r["split"] = split
            tmp = out / f"{split}_{gi:03d}.tmp"
            pq.write_table(pa.Table.from_pylist(rows), str(tmp))
            tmp.rename(shard)                               # only complete shards get the final name
            done_rows += len(rows)
            mb = sum(p.stat().st_size for p in out.glob("*.parquet")) / 1e6
            print(f"{split} group {gi + 1}/{n} | rows this run {done_rows} | "
                  f"{mb:.0f} MB on disk | {time.time() - t0:.0f}s", flush=True)

    # final check: reopen one shard and decode its first row
    first = sorted(out.glob("*.parquet"))[0]
    row = pq.read_table(first).slice(0, 1).to_pylist()[0]
    img = Image.open(io.BytesIO(row["image"]))
    msk = Image.open(io.BytesIO(row["mask"]))
    print("\nCHECK:", first.name, "| image", img.size, img.mode, "| mask", msk.size, msk.mode)
    total = sum(p.stat().st_size for p in out.glob("*.parquet"))
    print(f"shards: {len(list(out.glob('*.parquet')))} | total {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
