"""Training loop.

- validates on the VALIDATION split after every epoch (the test split is never loaded here)
- saves last.pt after every epoch (atomic write) and best.pt when validation mean IoU improves
- can resume from a last.pt with --resume-from
- appends one JSON line per epoch to log.jsonl
Run from the repo root:  python -m src.train --config configs/x.yaml --shards DIR --out DIR
"""
import argparse, json, math, os, random, shutil, time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from transformers import SegformerForSemanticSegmentation

from src.dataset import DSADMaster, ORGANS
from src.losses import masked_organ_loss
from src.metrics import image_ious, per_organ_mean
from src.sampling import make_weights, expected_share, row_organs


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def subset(ds, n):
    """n evenly spaced items (n=0 means all). Used for smoke tests."""
    if not n or n >= len(ds):
        return ds
    return Subset(ds, np.linspace(0, len(ds) - 1, n).astype(int).tolist())


def save_atomic(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)              # a half-written file never gets the real name


@torch.no_grad()
def validate(model, loader, dev):
    model.eval()
    all_iou, all_org = [], []
    for b in loader:
        x, m, o = b["image"].to(dev), b["mask"].to(dev), b["organ"].to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(pixel_values=x).logits
        all_iou.append(image_ious(logits.float(), m, o).cpu())
        all_org.append(o.cpu())
    per = per_organ_mean(torch.cat(all_iou), torch.cat(all_org))
    named = {ORGANS[k]: round(v, 4) for k, v in per.items()}
    return float(np.mean(list(per.values()))), named


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shards", required=True, help="folder with the dsad640 parquet shards")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-images", type=int, default=0, help="smoke test: N images per split")
    ap.add_argument("--epochs", type=int, default=0, help="override the config (smoke test)")
    ap.add_argument("--resume-from", default="", help="path to a last.pt")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "this script expects a GPU session"
    dev = torch.device("cuda")
    cfg = yaml.safe_load(open(args.config))
    epochs = args.epochs or cfg["epochs"]
    blank = cfg.get("blank_from_row")                    # None, or the first row to black out
    aug = cfg.get("augment")                             # None, or a dict (training pictures only)
    organ_weights = cfg.get("organ_weights")             # None, or a dict organ -> weight (training only)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config_used.yaml")
    set_seed(cfg["seed"])

    nth = 10 if args.max_images else 1                  # smoke test: spread over organs, load less
    train_ds = subset(DSADMaster(args.shards, "train", every_nth_shard=nth, blank_from_row=blank,
                                 augment=aug), args.max_images)
    val_ds = subset(DSADMaster(args.shards, "validation", every_nth_shard=nth,
                               blank_from_row=blank), args.max_images)      # never augmented
    print(f"train images: {len(train_ds)} | validation images: {len(val_ds)} | epochs: {epochs} | "
          f"blank_from_row: {blank} | augmentation: {'on' if aug else 'off'} | "
          f"organ sampling weights: {'on' if organ_weights else 'off'}")

    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    if organ_weights:
        organs = row_organs(train_ds)
        weights = make_weights(organs, organ_weights)
        share = expected_share(organs, weights)
        print("expected share of each epoch by organ:", {o: round(s * 100, 1) for o, s in sorted(share.items())})
        # same number of pictures per epoch, drawn with replacement according to the weights
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True, generator=g)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler, generator=g,
                                  num_workers=2, pin_memory=True, drop_last=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=g,
                                  num_workers=2, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=2, pin_memory=True)

    model = SegformerForSemanticSegmentation.from_pretrained(
        cfg["pretrained"], num_labels=len(ORGANS)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler()
    total_steps = len(train_loader) * epochs
    warm = min(cfg.get("warmup_steps", 100), max(1, total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))

    start_epoch, best, best_per = 0, -1.0, {}
    if args.resume_from:
        ck = torch.load(args.resume_from, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best, best_per = ck["epoch"], ck["best"], ck["best_per"]
        print(f"resumed from {args.resume_from}: continuing at epoch {start_epoch + 1}, best so far {best:.4f}")

    for epoch in range(start_epoch, epochs):
        model.train()
        t0, losses = time.time(), []
        for b in train_loader:
            x, m, o = b["image"].to(dev), b["mask"].to(dev), b["organ"].to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(pixel_values=x).logits
            loss = masked_organ_loss(logits.float(), m, o, cfg["dice_weight"], cfg.get("excl_weight", 0.0),
                                     b["absent"].to(dev), cfg.get("absent_weight", 0.0))
            if not math.isfinite(loss.item()):
                raise RuntimeError("loss is NaN or infinite; stopping so we can look at it")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())

        val_miou, per = validate(model, val_loader, dev)
        improved = val_miou > best
        if improved:
            best, best_per = val_miou, per
        rec = {"epoch": epoch + 1, "train_loss": round(float(np.mean(losses)), 4),
               "val_mean_iou": round(val_miou, 4), "val_per_organ": per,
               "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0)}
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"epoch {epoch + 1}/{epochs} | train loss {rec['train_loss']} | "
              f"val mean IoU {rec['val_mean_iou']} {'(best)' if improved else ''} | {rec['seconds']}s", flush=True)

        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "epoch": epoch + 1, "best": best,
                     "best_per": best_per, "config": cfg}, out / "last.pt")
        if improved:
            save_atomic({"model": model.state_dict(), "epoch": epoch + 1, "val_mean_iou": val_miou,
                         "val_per_organ": per, "config": cfg}, out / "best.pt")

    print(f"\nbest validation mean IoU {best:.4f}; per organ at that epoch:")
    for k, v in best_per.items():
        print(f"  {k:28s} {v:.3f}")


if __name__ == "__main__":
    main()
