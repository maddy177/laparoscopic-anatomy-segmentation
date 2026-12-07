# laparoscopic-anatomy-segmentation
Anatomy segmentation with uncertainty for laparoscopic surgery images (education only)

## Status
Work in progress. Milestones M0-M3 done; M4 (error analysis, run 002) in progress.

## Disclaimer
Educational research project. Outputs may be wrong. Not a medical device, not for clinical use,
never to guide real surgery.

## Data
DSAD (Dresden Surgical Anatomy Dataset), CC BY 4.0, via Hugging Face (nct-tso/dsad).
Robot-assisted rectal resections, 32 surgeries, 11 structures, one labelled structure per image.
Labels are the dataset authors' work. Display of labels was reviewed at a glance by a medical
student; no independent audit was done.
Official split by surgery (21 / 3 / 8): splits/dsad_split_v1.json. The test split is locked.

## Results log (validation split only, 3 surgeries, so differences of a few hundredths are noise)
| Run | Model | Mean IoU (11 organs) | Notes |
|---|---|---|---|
| baseline-nothing | none | 0.000 | predicts the organ nowhere |
| baseline-whole-frame | none | 0.083 | predicts the organ everywhere; per organ 0.011 (intestinal veins) to 0.277 (abdominal wall) |
| run001 | SegFormer-B0, 640x512, 30 epochs | 0.595 (mean of last 5 epochs) | ureter 0.30 and vesicular glands 0.38 weakest; paints organs where flags say absent (see docs/decisions.md) |
| run002 | SegFormer-B0 + exclusivity loss | 0.556 (mean of two runs: 0.549, 0.5625) | false alarms 23% vs 57% for run001; costs about 0.03-0.04 IoU |
