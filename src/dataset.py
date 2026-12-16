"""Loader for the 640x512 master copy (parquet shards built by src/prepare.py)."""
import glob, io
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.augment import augment as augment_pair
from src.preprocess import blank_rows_from

ORGANS = ["abdominal_wall", "colon", "inferior_mesenteric_artery", "intestinal_veins",
          "liver", "pancreas", "small_intestine", "spleen", "stomach", "ureter",
          "vesicular_glands"]                      # 11 segmented organs (uterus is not one)
ORGAN_TO_IDX = {o: i for i, o in enumerate(ORGANS)}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet statistics, which the
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)    # pretrained weights expect


def absent_vector(flags, k):
    """flags: 11 bools, the weak presence flags in ORGANS order; k: index of the labelled organ.
    Returns an (11,) bool array: True where the flag says the organ is absent AND the flags can
    be trusted. If the labelled organ itself is not flagged visible, the flags contradict the
    mask, so nothing from that image is trusted."""
    flags = np.asarray(flags, dtype=bool)
    if not flags[k]:
        return np.zeros(len(flags), dtype=bool)
    absent = ~flags
    absent[k] = False
    return absent


class DSADMaster(Dataset):
    def __init__(self, shard_dir, split, every_nth_shard=1, blank_from_row=None, augment=None):
        # shards are sorted by organ, so every_nth_shard > 1 gives a spread of organs
        files = sorted(glob.glob(f"{shard_dir}/{split}_*.parquet"))[::every_nth_shard]
        assert files, f"no shards found for split '{split}' in {shard_dir}"
        self.blank_from_row = blank_from_row         # None, or the first row to black out
        self.augment = augment                       # None, or a dict of settings (training only)
        self.salt = 0                                # changes the random draws; used by visual checks
        self.rows = []
        for f in files:
            self.rows += pq.read_table(
                f, columns=["surgery_id", "frame_id", "organ", "image", "mask"] + ORGANS).to_pylist()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = np.asarray(Image.open(io.BytesIO(r["image"])).convert("RGB"), dtype=np.float32) / 255.0
        img = blank_rows_from(img, self.blank_from_row)      # hide the on-screen strip, if asked
        soft = np.asarray(Image.open(io.BytesIO(r["mask"])), dtype=np.float32) / 255.0
        mask = (soft >= 0.5).astype(np.float32)    # keep pixels at least half covered
        if self.augment:
            # a different draw for every picture and every epoch (workers are re-seeded each epoch)
            rng = np.random.default_rng([torch.initial_seed() % (2 ** 32), i, self.salt])
            img, mask, _ = augment_pair(img, mask, rng, self.augment, self.blank_from_row)
        img = (img - MEAN) / STD
        k = ORGAN_TO_IDX[r["organ"]]
        absent = absent_vector([bool(r[o]) for o in ORGANS], k)
        return {"image": torch.from_numpy(img).permute(2, 0, 1),     # (3, 512, 640)
                "mask": torch.from_numpy(mask)[None],                # (1, 512, 640)
                "organ": k,
                "absent": torch.from_numpy(absent),                  # (11,) bool
                "surgery_id": str(r["surgery_id"])}
