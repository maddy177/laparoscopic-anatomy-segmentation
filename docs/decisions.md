# Decisions and findings (running log, last updated December 2026)

## Scope and rules
- Educational research prototype. Not a medical device; never for guiding real surgery. Public demo
  postponed until the model is good. A request to a medical institution for de-identified video is
  a far-future item (a phased draft letter exists outside this repository).
- Dataset: DSAD, CC BY 4.0, Hugging Face `nct-tso/dsad`. 32 robot-assisted rectal operations, 11 structures.
- Official split by operation (21 / 3 / 8), frozen in `splits/dsad_split_v1.json` and pinned by a
  test. The test split is locked: no script loads it until the final evaluation.
- Compute: free Kaggle T4. Laptop is only a remote control.
- `nvidia/mit-b0` weights are non-commercial; keep this in the model card.

## Data findings (all verified in notebooks)
- single_organ config: 13,195 rows (train 7,889 / validation 1,978 / test 3,328). One mask per
  image; about 71% of train images show two or more organs, so other organs are "unknown", not background.
- multi_organ has no flag columns, 1,430 images, 7 organs, and equals the single_organ stomach rows
  (counts 863/202/365; stomach mask areas agree on 1,064 of 1,065 train+validation rows).
- `frame_id` is most likely a per-organ counter; the unique key is (surgery_id, organ, frame_id).
- No mask is empty; 80 masks cover under 0.1% of the frame (ureter 28). Median coverage runs from
  24.7% (abdominal wall) to 0.86% (ureter).
- Weak flags: in 69 of 13,195 rows the labelled organ is not flagged visible (train 8, validation 2,
  test 59; 54 of the test rows are spleen in test operation 14, frames 0-53, all flags off although
  the masks are valid). When a flag says "absent", the organ was annotated in 7.0% of cases for
  abdominal wall, 5.4% colon, 1.9% pancreas, 0.8% small intestine, 0.3% liver, 0.1% spleen
  (stomach subset, train+validation, 7 organs only). Flags miss some annotated organs (pancreas
  flag catches 86%, small intestine 89%, colon 93%).
- Organs are effectively exclusive: 0.031% of labelled pixels are claimed by two organs (7 organs).
- The paper's abstract says the multi-organ set has all 11 structures; the Hugging Face copy has 7.
  Unexplained.
- On-screen strip: brightness about 107 down to row 476, 86.5 at row 480, about 40 over rows 484-504,
  black border at the very bottom; 0.19% of labelled pixels lie in rows 482-511. Left, right and top
  borders are 1-4 pixels and already black; labels reach the frame edge, so borders are not cropped.
  A red warning banner appears in only some frames (seen in operation 03).
- Public alternatives, not used so far: CholecSeg8k, Endoscapes, Cholec80 (non-commercial; some
  videos overlap across CAMMA datasets), ATLAS-120k (gated, videos from YouTube). Planned later: test
  on CholecSeg8k for the shared classes (liver, abdominal wall).

## Training copy
- `src/prepare.py` builds a 640x512 copy: photos JPEG q95, masks 8-bit soft masks (2x2 box average,
  5 levels), thresholded at 0.5 in training. 197 parquet shards, 1.40 GB, about 23 minutes. Stored as
  the output of Kaggle notebook dsad-05 (never re-save that notebook). Verified: shards match the
  frozen split, no leakage, maximum mask-area change 0.0014 points, no mask vanishes at threshold 0.5.
- Why 640x512: masks under 100 pixels: 4 at 640x512, 15 at 512x416, 47 at 384x320 (19 of them
  ureter). Whole frames fit on a T4 (batch 8: 3.0 GB, 0.16 s/step). Full 1280x1024 is plausible by
  extrapolation (unmeasured); storage is the blocker.

## Model and training
- SegFormer-B0 (`nvidia/mit-b0`), 11 sigmoid outputs (one per organ). Loss: BCE + Dice on the
  labelled organ's output; optional exclusivity term (other outputs towards 0 inside the labelled
  region) and absent-flag term (outputs flagged absent towards 0 at every pixel; images whose own
  flag contradicts their mask contribute nothing). fp16, AdamW (lr 2e-4, weight decay 0.01), batch 8,
  30 epochs, warm-up + cosine schedule, seed 0.
- `src/train.py` validates every epoch, saves `last.pt` each epoch and `best.pt`, resumes with
  `--resume-from`, logs `log.jsonl`. The best epoch is chosen on 3 validation operations, so it is
  noisy; comparisons use the mean of the last 5 epochs.
- Evaluation scripts read preprocessing (`blank_from_row`) from the checkpoint's own config.

## Run log (validation split)
| Run | Config | Last-5 mean IoU | IoU at 0.5 | False alarms at 0.5 | Painted nothing at 0.5 |
|---|---|---|---|---|---|
| baseline nothing | | 0.000 | | | |
| baseline whole frame | | 0.083 | | | |
| 001 | segformer_b0_640x512 | 0.585 and 0.595 | 0.594 | 56.7% | 1.5% |
| 002 | + exclusivity 1.0 | 0.549 and 0.5625 | 0.561 | 23.0% | 4.5% |
| 003 | + absent flags 0.3 | 0.538 | 0.538 | 10.9% | 7.6% |
| 004 | + strip blanked (row 480) | 0.548 | 0.547 | 10.7% | 6.2% |
| 005 | + augmentation | in progress (notebook dsad-27) | | | |
Training takes about 208-225 s per epoch (about 1h50m per run).

## Findings by run
- Noise: two runs of the same recipe differ by 0.010-0.013 in the last-5 mean (run 001: 0.585 vs
  0.595; run 002: 0.549 vs 0.5625). Per-operation means for run 001: 0.577 / 0.646 / 0.578.
  Differences under about 0.02 are not believable yet.
- Run 001 failures: worst frames are mostly tiny labels (0.2-4% of the frame) at image edges, in
  dark areas or beside instruments. The ureter is painted as nothing on 10.8% of images and below IoU
  0.1 on 38.5%. False alarms include real organ confusions (small intestine over a labelled liver,
  liver over spleen). Cause: independent sigmoid outputs trained on positives only.
- Run 002 (exclusivity): false alarms 56.7% -> 23.0%, IoU -0.03 to -0.04. Threshold sweep shows it is
  a real gain: run 001 needs threshold 0.99 to reach 28.4% false alarms (IoU 0.505), while run 002 at
  threshold 0.3 has 26.2% (IoU 0.573). Liver improved in every operation.
- Run 003 (absent flags): false alarms 23.0% -> 10.9%; abdominal wall 95.6% -> 25.0% with IoU
  unchanged. Cost: liver 0.571 -> 0.456, stomach 0.518 -> 0.428, ureter 0.296 -> 0.255. The decline
  is spread over all three operations (0.577/0.646/0.578 -> 0.541/0.632/0.543 -> 0.516/0.610/0.526).
  At about 11% false alarms run 002 scores 0.448 and run 003 scores 0.538.
- Painted-nothing rate (run 001 -> 002 -> 003): ureter 10.8 -> 18.2 -> 27.3%, stomach 0.5 -> 10.4 ->
  19.3%, liver 2.0 -> 0.7 -> 8.2%. Each added term makes the model more cautious. Lowering the
  threshold from 0.5 to 0.1 recovers part of it for run 003 (stomach 19.3 -> 12.9%, ureter
  27.3 -> 17.3%) and raises mean IoU 0.538 -> 0.565 while false alarms rise 10.9 -> 18.1%. Even at
  threshold 0.02, 9.5% of ureter and 6.4% of stomach images get nothing.
- Run 004 (strip blanked): IoU +0.006 to +0.011 at thresholds 0.02-0.9, false alarms equal or
  slightly lower; ureter 0.255 -> 0.299, liver 0.456 -> 0.524, spleen 0.635 -> 0.587. The effect is the
  same size as run-to-run noise, so NOT proven. Kept (costs about 0.2-0.3% of labelled pixels;
  removes non-anatomical input). Run 003/004 remain the working baselines.
- Viewer reviews: remaining false alarms in run 003 look more ambiguous than run 002's (some may be
  flag errors); missed organs concentrate on small, dark or edge-of-frame labels.

## Decisions
- Compare experiments by the last-5-epoch mean, never the best epoch; always report false alarms next
  to IoU; the 0.5 threshold is a default, per-organ thresholds will be chosen on validation.
- Smaller loss weights are low priority (they probably move along the same IoU vs false-alarm curve).
  Next experiments should shift the curve: augmentation (run 005), then something aimed at the ureter.

## Lessons (process)
- Long jobs go through Save & Run All, never the editor; never stop an editor session before its
  outputs are saved. Print everything needed into the notebook output; downloads are optional.
- Notebook inputs attach a specific version; refresh the input after a new commit.
- A check that has never failed may not work: tests plant deliberate leaks and errors.

## Open questions
- How reliable are the labels? Clinician review is still missing.
- Does the model generalise to another hospital or operation? Not tested yet.
- Which structures can honestly be reported given only 3 validation operations?

## Next
Run 005 (augmentation) -> sweep and compare -> ureter-focused work -> "unsure" feature and per-organ
thresholds on validation -> smoothing test on continuous video (CholecSeg8k) -> single final test
evaluation + cross-dataset test -> model card and limitations -> simple replay and quiz demo.
