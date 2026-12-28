# Decisions and findings (running log, last updated December 2026)

## Scope and rules
- Educational research prototype. Not a medical device; never for guiding real surgery. Public demo
  postponed until the model is good. A request to a medical institution for de-identified video is
  a far-future item (a phased draft letter exists outside this repository).
- Dataset: DSAD, CC BY 4.0, Hugging Face `nct-tso/dsad`. 32 robot-assisted rectal operations, 11 structures.
- Official split by operation (21 / 3 / 8), frozen in `splits/dsad_split_v1.json` and pinned by a
  test. The test split is locked: no script loads it until the final evaluation.
- Compute: free Kaggle T4. Laptop is only a remote control. GPU commits usually wait in a queue for
  hours (often overnight), so related jobs are bundled into one notebook where possible.
- `nvidia/mit-b0` (and b2) weights are non-commercial; keep this in the model card.

## Data findings (all verified in notebooks)
- single_organ config: 13,195 rows (train 7,889 / validation 1,978 / test 3,328). One mask per
  image; about 71% of train images show two or more organs, so other organs are "unknown", not background.
- Training pictures per organ: colon 895, stomach 863, abdominal wall 756, ureter 732, small intestine 729,
  vesicular glands 702, pancreas 680, spleen 673, inferior mesenteric artery 643, intestinal veins 613, liver 603.
- multi_organ has no flag columns, 1,430 images, 7 organs, and equals the single_organ stomach rows
  (counts 863/202/365; stomach mask areas agree on 1,064 of 1,065 train+validation rows).
- `frame_id` is most likely a per-organ counter; the unique key is (surgery_id, organ, frame_id).
- No mask is empty; 80 masks cover under 0.1% of the frame (ureter 28). Median coverage runs from
  24.7% (abdominal wall) to 0.86% (ureter).
- Weak flags: in 69 of 13,195 rows the labelled organ is not flagged visible (train 8, validation 2,
  test 59; 54 of the test rows are spleen in test operation 14, frames 0-53, all flags off although
  the masks are valid). When a flag says "absent", the organ was annotated in 7.0% of cases for
  abdominal wall, 5.4% colon, 1.9% pancreas, 0.8% small intestine, 0.3% liver, 0.1% spleen
  (stomach subset, train+validation, 7 organs only). Flags also miss some annotated organs.
- Organs are effectively exclusive: 0.031% of labelled pixels are claimed by two organs (7 organs).
- On-screen strip: brightness about 107 down to row 476, 86.5 at row 480, about 40 over rows 484-504,
  black border at the very bottom; 0.19% of labelled pixels lie in rows 482-511. Left, right and top
  borders are 1-4 pixels and already black; labels reach the frame edge, so borders are not cropped.
  Warning banners (for example about the console height limit) appear in only some frames.
- Public alternatives, not used so far: CholecSeg8k, Endoscapes, Cholec80 (non-commercial; some
  videos overlap across CAMMA datasets), ATLAS-120k (gated). Planned later: test on CholecSeg8k for
  the shared classes (liver, abdominal wall).

## Training copy
- `src/prepare.py` builds a 640x512 copy: photos JPEG q95, masks 8-bit soft masks, thresholded at
  0.5 in training. 197 parquet shards, 1.40 GB, about 23 minutes. Stored as the output of Kaggle
  notebook dsad-05 (never re-save that notebook). Verified: shards match the frozen split, no
  leakage, maximum mask-area change 0.0014 points.
- Why 640x512: masks under 100 pixels: 4 at 640x512, 15 at 512x416, 47 at 384x320 (19 of them
  ureter). Whole frames fit on a T4 (batch 8: 3.0 GB, 0.16 s/step).

## Model and training
- SegFormer-B0 (`nvidia/mit-b0`), 11 sigmoid outputs (one per organ). Loss: BCE + Dice on the
  labelled organ's output; optional exclusivity term and absent-flag term (images whose own flag
  contradicts their mask contribute nothing to the absent term). fp16, AdamW (lr 2e-4, weight decay
  0.01), batch 8, 30 epochs, warm-up + cosine schedule, seed 0.
- Training pictures: on-screen strip blanked (rows >= 480, `blank_from_row`), random brightness,
  contrast, saturation, blur, small rotation/scale/shift (`augment`), no flips. Validation pictures
  are never augmented.
- `src/train.py` validates every epoch, saves `last.pt` and `best.pt`, resumes with `--resume-from`,
  logs `log.jsonl`. The best epoch is chosen on 3 validation operations, so comparisons use the mean
  of the last 5 epochs. Evaluation scripts read preprocessing from the checkpoint's own config.

## Run log (validation split)
| Run | Change | Last-5 mean IoU | IoU at 0.5 | False alarms at 0.5 | Painted nothing at 0.5 |
|---|---|---|---|---|---|
| baseline nothing / whole frame | | 0.000 / 0.083 | | | |
| 001 | masked loss only | 0.585 and 0.595 | 0.594 | 56.7% | 1.5% |
| 002 | + exclusivity 1.0 | 0.549 and 0.5625 | 0.561 | 23.0% | 4.5% |
| 003 | + absent flags 0.3 | 0.538 | 0.538 | 10.9% | 7.6% |
| 004 | + strip blanked (row 480) | 0.548 | 0.547 | 10.7% | 6.2% |
| 005 | + augmentation | 0.563 | 0.562 | 11.2% | 6.1% |
| 006 | + hard-organ sampling (not adopted) | 0.558 | 0.556 | 11.6% | 5.0% |
| 007 | B2 backbone on the run 005 recipe | planned | | | |
Epoch time: about 208-224 s (runs 001-004), 261-272 s with augmentation (005-006).

## Findings by run
- Noise: two runs of the same recipe differ by 0.010-0.013 in the last-5 mean. Single organs swing by
  0.05-0.09 between runs (spleen: 0.635, 0.587, 0.679). Differences under about 0.02 are not believable yet.
- Run 001 failures: worst frames are mostly tiny labels at image edges, in dark areas or beside
  instruments. The ureter is painted as nothing on 10.8% of images. False alarms include real organ
  confusions. Cause: independent sigmoid outputs trained on positives only.
- Run 002 (exclusivity): false alarms 56.7% -> 23.0%, IoU -0.03 to -0.04; a real gain, not a
  threshold effect (run 001 needs threshold 0.99 to reach 28.4% false alarms at IoU 0.505; run 002 at
  0.3 has 26.2% at 0.573). Liver improved in every operation.
- Run 003 (absent flags): false alarms 23.0% -> 10.9% (abdominal wall 95.6% -> 25.0%) with IoU
  0.549 -> 0.538. Cost: liver 0.571 -> 0.456, stomach 0.518 -> 0.428, ureter 0.296 -> 0.255.
  At about 11% false alarms run 002 scores 0.448 and run 003 scores 0.538.
- Painted-nothing rate (runs 001 -> 002 -> 003): ureter 10.8 -> 18.2 -> 27.3%, stomach 0.5 -> 10.4 ->
  19.3%, liver 2.0 -> 0.7 -> 8.2%. Each added term makes the model more cautious.
- Run 004 (strip blanked): +0.006 to +0.011 IoU at thresholds 0.02-0.9; same size as noise, NOT
  proven. Kept (costs 0.2-0.3% of labelled pixels; removes non-anatomical input).
- Run 005 (augmentation): last-5 0.563, higher than run 004 in 25 of 30 epochs and at every sweep
  threshold (+0.006 to +0.012 at matched false alarms). About half of the mean gain is spleen
  (0.587 -> 0.679); without it the gain is +0.007. Ureter 0.299 -> 0.282 and stomach 0.445 -> 0.432
  did not improve. Kept; run 005 is the working baseline.
- Run 006 (hard-organ sampling: ureter drawn at 19.0% of each epoch, stomach, inferior mesenteric
  artery, vesicular glands 1.36 views per picture, others 0.68): last-5 0.558, curve 0.006-0.011 below
  run 005 at matched false alarms. Ureter 0.282 -> 0.291 (painted-nothing 19.5% -> 19.9%), stomach
  0.432 -> 0.452 (painted-nothing 20.3% -> 12.4%), inferior mesenteric artery -0.020, colon -0.021,
  pancreas -0.026, small intestine -0.024. Failed two of three pre-set criteria (ureter IoU +0.03,
  painted-nothing -4 points, mean >= 0.548). Not adopted. More exposure does not help the ureter.

## Analyses without training
- Resolution ceiling (dsad-28, validation masks): the best IoU a perfect model could get with the
  current 160x128 output map is 0.986 averaged over organs and 0.973 for ureter and intestinal veins
  (960x768 input: 0.990 / 0.981; 1280x1024: 0.996 / 0.992); no image has a ceiling below 0.5; median
  ureter label 173 cells. Resolution is not what limits the ureter (0.28) or stomach (0.43); a
  high-resolution or specialist run is not planned. More input detail for the encoder is untested.
- Per-organ thresholds (dsad-29, run 005 sweep): a uniform per-organ false-alarm budget does worse than
  a single global threshold (budget 10%: 0.532; 15%: 0.552; global curve about 0.547 and 0.567),
  because abdominal wall and colon cannot reach the budget at any threshold (their flags are wrong in
  7.0% and 5.4% of "absent" pictures) and get forced to 0.99. A hand-set rule (0.5 for abdominal wall,
  colon, small intestine, pancreas, veins; 0.2 for liver, inferior mesenteric artery, stomach, ureter;
  0.1 for spleen and vesicular glands) gives IoU 0.576, false alarms 13.1%, painted-nothing 4.3% (single
  0.5: 0.562 / 11.2% / 6.1%; global curve at 13.1%: about 0.571). The gain over one lower threshold is
  about 0.005, within noise, and thresholds were chosen on the same validation operations that score
  them; the test split will give the honest figure.
- Confidence reliability (dsad-30, run 005): above 0.5 pixels are 90-95% correct for abdominal wall,
  colon, liver, pancreas, small intestine, spleen, stomach; 86% veins, 82% inferior mesenteric artery,
  79% ureter, 58% vesicular glands. Between 0.2 and 0.5 only about 45-56% are correct (stomach 76%,
  vesicular glands 34%), so a hatched "unsure" band is meaningful for most organs (the stomach's sure
  line should be about 0.2). The band holds only 2-5% of true pixels: most missed pixels are confident
  misses (probability under 0.2 for 65% of ureter pixels, 49% vesicular glands, 44% inferior
  mesenteric artery, 40% stomach), so shading cannot flag omissions and the tool must say these
  organs are often missed. Sure-zone stray pixels on pictures flagged absent: abdominal wall and colon
  1.0% of the frame, small intestine 0.34%, others under 0.12%.

## Decisions
- Compare experiments by the last-5-epoch mean, never the best epoch; always report false alarms next
  to IoU; pre-register pass/fail criteria before reading a result.
- Run 005 is the working baseline. Next: run 007 = SegFormer-B2 on the run 005 recipe (lr 1e-4 at
  batch 8, a guess for a larger network), after a speed and memory check inside the same notebook.
- Product statement: for ureter, vesicular glands and inferior mesenteric artery the tool must say
  "often missed"; absence of an outline proves nothing for them.

## Lessons (process)
- Long jobs go through Save & Run All, never the editor; never stop an editor session before its
  outputs are saved. Print everything needed into the notebook output; downloads are optional.
- Notebook inputs attach a specific version; refresh the input after a new commit. Check that a
  notebook is linked to GitHub before committing it (dsad-04 was once missed).
- A check that has never failed may not work: tests plant deliberate leaks and errors. A failing test
  can be a test bug (the bucketing test compared float32 with float64 edges).
- GPU commits queue for hours; bundle scoring, sweeps and calibration into the training notebook.

## Open questions
- How reliable are the labels? Clinician review is still missing.
- Does the model generalise to another hospital or operation? Not tested yet.
- Which structures can honestly be reported given only 3 validation operations?

## Next
Run 007 (B2) -> choose final thresholds and the "unsure" band on validation -> smoothing test on
continuous video (CholecSeg8k) -> single final test evaluation + cross-dataset test -> model card
and limitations -> simple replay and quiz demo -> clinician review.
