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

## Diagnostics after run 001
- Failure review (validation): worst frames per organ are mostly tiny labels (0.2-2.2% of the frame) at image edges, in dark areas or beside instruments. False alarms include real organ confusions (small intestine painted over an annotated liver, liver over spleen). Cause: channels are independent sigmoids trained on positives only.
- Mask overlap (multi_organ train, 863 images, 7 organs): 0.031% of labelled pixels are claimed by two organs, so organs are effectively exclusive. Not checked for ureter, vessels, vesicular glands.
- multi_organ has no presence-flag columns; its rows equal the single_organ stomach rows (counts 863/202/365, stomach mask areas agree in 1,064 of 1,065 train+validation rows).
- Flag reliability (7 organs, stomach subset, train+validation): when a flag says 'absent', the organ was annotated in 7.0% of cases for abdominal wall, 5.4% colon, 1.9% pancreas, 0.8% small intestine, 0.3% liver, 0.1% spleen. Flags miss some annotated organs (pancreas flag catches 86%, small intestine 89%, colon 93%). Abdominal-wall false alarms (about 95%) are therefore mostly real over-painting.

## Run 002: exclusivity term (excl_weight 1.0)
- Two runs of the same recipe: last-5-epoch mean validation IoU 0.549 (editor run, checkpoints lost) and 0.5625 (committed run). Run 001 gave 0.585 and 0.595. Exclusivity costs about 0.03-0.04 IoU.
- Per organ at threshold 0.5 (run 001 -> run 002): stomach 0.627 -> 0.518, IMA 0.483 -> 0.414, vesicular glands 0.380 -> 0.317, spleen 0.671 -> 0.619, small intestine 0.820 -> 0.775, colon 0.723 -> 0.694; liver improves 0.541 -> 0.571.
- Mean false-alarm rate over 11 organs at 0.5: 56.7% -> 23.0%. Ureter paints nothing on 18.2% of images (run 001: 10.8%).
- Threshold sweep (0.3-0.99, notebook dsad-16): run 001 needs threshold 0.99 to reach 28.4% false alarms, at IoU 0.505; run 002 at threshold 0.3 has 26.2% false alarms at IoU 0.573. At a matched false-alarm rate, exclusivity is about 0.07 IoU better, so it is a real gain and not a threshold effect. Abdominal wall false alarms stay at 59-72% even at 0.99.

## Run 003 (prepared)
- Run 002 plus an absent-flag term: channels flagged absent are pushed towards 0 at every pixel (absent_weight 0.3). Images whose own flag contradicts their mask contribute nothing; flagged-visible-but-unlabelled stays ignored. Code and tests added (20 tests passing in total); loader check done on CPU.
- Lessons: long jobs go through Save & Run All; never stop an editor session before its outputs are saved; print everything needed into the notebook output.
- Far future (not now): a request to a medical institution for de-identified video (draft letter prepared, phased: no-data review, data stays on site, limited transfer).

## Next
- Train run 003; sweep all three runs; then HUD-strip masking and augmentation as single-change runs; then the "unsure" feature, final locked test, model card, demo.
