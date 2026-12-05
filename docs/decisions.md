# Decisions and findings (running log)

## Scope and rules
- Educational research project. Not a medical device, never for guiding real surgery. Deployment and public demo postponed until the model is good.
- Dataset: DSAD (Dresden Surgical Anatomy Dataset), CC BY 4.0, Hugging Face repo nct-tso/dsad. Robot-assisted rectal resections, 32 surgeries, 11 structures. Labels are the dataset authors' work (three annotators plus expert review, per the dataset card). A medical student looked at the displayed labels at a glance; no independent audit was done.
- Official split by surgery (21 train / 3 validation / 8 test), frozen in splits/dsad_split_v1.json and pinned by a test. The test split is locked: no script loads it until the final evaluation.
- Compute: free Kaggle GPU (T4). Laptop is only a remote control.
- NVIDIA's pretrained SegFormer weights (nvidia/mit-b0) are non-commercial; keep this in the model card.

## Data findings (verified in notebooks)
- single_organ config: 13,195 rows (train 7,889 / validation 1,978 / test 3,328). Each image has a mask for ONE organ only; according to the weak flags, 71% of train images show two or more organs, so the other organs are unknown, not background.
- multi_organ config is small (1,430 images, stomach subset, 7 organs, no ureter, vessels or vesicular glands). Used only for early exploration; spleen and small intestine have no validation/test images there.
- frame_id is most likely a per-organ counter (8 images compared by hash across organs); the unique key is (surgery_id, organ, frame_id).
- No mask is empty. 80 masks cover under 0.1% of the frame (ureter 28), probably annotation noise.
- Median mask coverage ranges from 24.7% (abdominal wall) to 0.86% (ureter).
- Weak presence flags are unreliable: in 69 of 13,195 rows the labelled organ is not flagged visible (train 8, validation 2, test 59; 54 of the test rows are the spleen in test surgery 14, frames 0-53, where all flags are off although the masks are valid). Use flags only as weak evidence.
- Public alternatives (not used so far): CholecSeg8k, Endoscapes, Cholec80 are non-commercial; videos overlap across some CAMMA datasets. Planned later: DSAD-trained model tested on CholecSeg8k for the shared classes (liver, abdominal wall).
- Mask overlap (multi_organ train, 863 images, 7 organs only): 0.031% of labelled pixels are claimed by two organs; 206 of 863 images have at least one overlapping pixel, biggest pairs liver+stomach and abdominal wall+stomach (about 29,000 pixels each over the whole set). Organs are effectively exclusive, which supports an exclusivity loss term. Not checked for ureter, vessels, vesicular glands.

## Master copy for training
- 640x512 master copy built by src/prepare.py: photos JPEG q95, masks 8-bit soft masks (2x2 box average, 5 levels), kept as hard masks at >= 0.5 in training. 197 parquet shards, 1.40 GB, built in about 23 minutes; stored as the output of Kaggle notebook dsad-05-build-master (never re-save that notebook).
- Verified: shards match the frozen split, no leakage, max mask-area drift 0.0014 points, no mask loses all pixels at threshold 0.5 (this only shows every mask keeps at least one pixel).
- Why 640x512: masks under 100 pixels: 4 at 640x512 (3 ureter, 1 vesicular gland), 15 at 512x416, 47 at 384x320 (19 of them ureter). Full 1280x1024 training is plausible on the GPU by extrapolation (unmeasured); storage is the blocker. Possible later experiment for thin organs.

## Model and training
- SegFormer-B0 (nvidia/mit-b0), 11 sigmoid channels (one per organ). Loss = BCE + Dice on the labelled organ's channel only (masked loss); other channels ignored. fp16 mixed precision, AdamW (lr 2e-4, weight decay 0.01), batch 8, 30 epochs, warmup + cosine schedule, no augmentation, seed 0.
- GPU smoke test (T4, 15.6 GB): whole 640x512 frames fit; batch 8 uses 3.0 GB at 0.16 s/step, batch 16 uses 5.8 GB at 0.30 s/step. Crops not needed.
- Overfit test (16 train images, 600 steps): mean IoU 0.67 (200 steps), 0.81 (400), 0.88 (600). Pancreas needed about 3x more steps (IoU 0.00 at 200). Shows the pipeline can learn, not that it generalises.
- src/train.py: validation every epoch, last.pt each epoch and best.pt, resume tested, log.jsonl. Best epoch is picked on 3 validation surgeries, so it is noisy.

## Run 001 results (validation only; final checkpoint = epoch 30)
- Mean IoU 0.48 after epoch 1, plateau 0.57-0.60 from epoch about 11. Mean of the last 5 epochs 0.595, final epoch 0.594, best epoch 20 = 0.596. About 208 s/epoch, 1h46m total. Train loss fell from 0.78 to 0.09 while validation stayed flat (overfitting).
- Per organ (mean of last 5 epochs): abdominal wall 0.84, small intestine 0.82, colon 0.72, spleen 0.67, stomach 0.63, pancreas 0.62, intestinal veins 0.54, liver 0.54, inferior mesenteric artery 0.48, vesicular glands 0.38, ureter 0.30.
- Baselines on validation: predict nothing = 0.000; paint the whole frame = 0.083 (per organ 0.011 to 0.277).
- Noise: an earlier identical-recipe run (lost editor session) had a last-5 mean of 0.585 vs 0.595. Per-surgery means 0.577 / 0.646 / 0.578. Differences under about 0.02 are not believable.
- Failure rates: model paints nothing on 10.8% of ureter images, IoU below 0.1 on 38.5% of them; liver IoU below 0.1 on 16.3% but paints nothing on only 2.0%.
- False alarms (images whose weak flag says the organ is absent; flags are imperfect, so this is an upper estimate): abdominal wall painted on 98.6% (mean 9.9% of the frame), colon 82.5%, small intestine 78.6%, stomach 76.9%, liver 60.4%, thin organs 28-47%. Likely cause: every training image contains its labelled organ, so no channel ever sees a negative. The mean IoU over labelled images overstates real quality.
- Rule for comparing experiments: use the mean of the last 5 epochs' validation mean IoU, not the best epoch, and also report false alarms.
- Failure review (validation, CPU viewer): worst frames per organ are mostly tiny labels (0.2-2.2% of the frame) at image edges, dark areas or beside instruments; the model either paints nothing or paints elsewhere. False alarms include genuine organ confusions: where annotators label an organ (liver, spleen), the model also paints another organ's channel over the same region (small intestine over liver, liver over spleen). Probable cause: channels are independent sigmoids trained on positives only. Two candidate fixes to test as separate runs: (a) absent-flag negatives, (b) exclusivity (pixels labelled as organ X are negatives for the other channels), subject to a mask-overlap check.

## Next
- Look at failures (viewer notebook), then run 002: absent-flagged channels trained towards "nothing here" (flag true but unlabelled stays ignored), compared with run 001 on IoU and false alarms.
- Later: augmentation, higher resolution for the ureter, uncertainty and abstaining, cross-dataset test, then a single final run on the locked test split.
