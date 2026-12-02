"""Loader for the 640x512 master copy (parquet shards built by src/prepare.py)."""
import glob, io
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

ORGANS = ["abdominal_wall", "colon", "inferior_mesenteric_artery", "intestinal_veins",
          "liver", "pancreas", "small_intestine", "spleen", "stomach", "ureter",
          "vesicular_glands"]                      # 11 segmented organs (uterus is not one)
ORGAN_TO_IDX = {o: i for i, o in enumerate(ORGANS)}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet statistics, which the
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)    # pretrained weights expect


class DSADMaster(Dataset):
    def __init__(self, shard_dir, split, every_nth_shard=1):
        # shards are sorted by organ, so every_nth_shard > 1 gives a spread of organs
        files = sorted(glob.glob(f"{shard_dir}/{split}_*.parquet"))[::every_nth_shard]
        assert files, f"no shards found for split '{split}' in {shard_dir}"
        self.rows = []
        for f in files:
            self.rows += pq.read_table(
                f, columns=["surgery_id", "frame_id", "organ", "image", "mask"]).to_pylist()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = np.asarray(Image.open(io.BytesIO(r["image"])).convert("RGB"), dtype=np.float32) / 255.0
        img = (img - MEAN) / STD
        soft = np.asarray(Image.open(io.BytesIO(r["mask"])), dtype=np.float32) / 255.0
        mask = (soft >= 0.5).astype(np.float32)    # keep pixels at least half covered
        return {"image": torch.from_numpy(img).permute(2, 0, 1),     # (3, 512, 640)
                "mask": torch.from_numpy(mask)[None],                # (1, 512, 640)
                "organ": ORGAN_TO_IDX[r["organ"]],
                "surgery_id": str(r["surgery_id"])}
