# Laparoscopic anatomy segmentation with uncertainty

An educational research prototype. It looks at a laparoscopic ("keyhole") surgery image, outlines and
names up to 11 abdominal structures, and is being built to say "unsure" instead of guessing.

**Status: work in progress (December 2026). This is not a medical device. Outputs can be wrong and
must never be used to guide real surgery or any decision about a patient. No patient data is stored
in this repository.**

## What exists today
- A trained segmentation model (SegFormer-B0) on the public DSAD dataset.
- A frozen, fair split by operation, with automated leakage tests.
- An honest evaluation on the validation split: per-organ scores, false-alarm rates, confidence
  cut-off curves, a confidence-reliability analysis, and saved failure analyses.
- Six logged training experiments (runs 001 to 006); a seventh (a bigger network) is planned.
- What does NOT exist yet: the "unsure" display itself, the final evaluation on the locked test split,
  a second dataset for testing, a finished model card, and any student-facing demo (replay and quiz).

## Data
- DSAD (Dresden Surgical Anatomy Dataset), CC BY 4.0, Hugging Face repo `nct-tso/dsad`.
  13,195 images from 32 robot-assisted rectal resections at one hospital, 11 structures.
- Each image has a mask for ONE structure only (partial labels), plus weak "which structures are
  visible" flags. The flags are usually right when they say "absent" (wrong in 0.1% to 7% of cases in
  the part we could check) but are not fully reliable.
- Official split by operation, saved in `splits/dsad_split_v1.json`: 21 train / 3 validation / 8 test
  operations. A test pins the exact membership. **The test split is locked: no script loads it until
  the one final evaluation.**
- Labels are the dataset authors' work. A medical student looked at displayed outlines briefly; no
  independent audit has been done.

## Method in one paragraph
Pictures are shrunk to 640x512 (photos as JPEG, masks as soft masks so thin structures are not
erased; see `src/prepare.py`). A pretrained SegFormer has 11 output maps, one per organ. Because each
training image is labelled for only one organ, the loss scores only what is known: the labelled
organ's outline; optionally "inside the outline, no other organ" (exclusivity); and optionally
"organs flagged absent are off everywhere" (absent-flag term). See `src/losses.py`. The on-screen
display strip at the bottom of the frame is blacked out (rows 480 and below), and training pictures
get small random changes (brightness, contrast, blur, small rotation, scale and shift).

## Results (validation split, 3 operations; differences under about 0.02 are within noise)
Mean IoU over 11 organs (1.0 = perfect overlap, mean of the last 5 epochs) and, at threshold 0.5, the
final-epoch IoU and the mean false-alarm rate. A false alarm means painting an organ on a picture
where the dataset says it is absent (partly flag errors for abdominal wall and colon).

| Run | Change | Last-5 mean IoU | IoU at 0.5 | False alarms at 0.5 |
|---|---|---|---|---|
| baseline: nothing | predict no organ | 0.000 | | |
| baseline: whole frame | paint everything | 0.083 | | |
| 001 | masked loss only | 0.590 (two runs: 0.585, 0.595) | 0.594 | 56.7% |
| 002 | + exclusivity | 0.556 (two runs: 0.549, 0.5625) | 0.561 | 23.0% |
| 003 | + absent flags | 0.538 (one run) | 0.538 | 10.9% |
| 004 | + on-screen strip blanked | 0.548 (one run) | 0.547 | 10.7% |
| 005 | + augmentation | 0.563 (one run) | 0.562 | 11.2% |
| 006 | + hard organs sampled more often (not adopted) | 0.558 (one run) | 0.556 | 11.6% |

Per organ, IoU at threshold 0.5, final epoch:

| Organ | 001 | 002 | 003 | 004 | 005 | 006 |
|---|---|---|---|---|---|---|
| abdominal wall | 0.838 | 0.835 | 0.829 | 0.832 | 0.827 | 0.833 |
| small intestine | 0.820 | 0.775 | 0.771 | 0.763 | 0.788 | 0.764 |
| colon | 0.723 | 0.694 | 0.677 | 0.684 | 0.697 | 0.676 |
| spleen | 0.671 | 0.619 | 0.635 | 0.587 | 0.679 | 0.675 |
| stomach | 0.627 | 0.518 | 0.428 | 0.445 | 0.432 | 0.452 |
| pancreas | 0.617 | 0.616 | 0.617 | 0.610 | 0.625 | 0.599 |
| intestinal veins | 0.541 | 0.519 | 0.524 | 0.552 | 0.538 | 0.557 |
| liver | 0.541 | 0.571 | 0.456 | 0.524 | 0.543 | 0.526 |
| inferior mesenteric artery | 0.483 | 0.414 | 0.398 | 0.394 | 0.428 | 0.408 |
| vesicular glands | 0.380 | 0.317 | 0.328 | 0.328 | 0.344 | 0.335 |
| ureter | 0.295 | 0.296 | 0.255 | 0.299 | 0.282 | 0.291 |

What the experiments showed:
- Exclusivity and the absent-flag term are real gains in reliability (false alarms 57% to 11%) at a
  cost in recall; at matched false alarms run 003 beats run 002 (0.538 vs 0.448 at about 11%).
- Blanking the on-screen strip (004) and augmentation (005) each moved the score by about +0.01,
  the size of run-to-run noise, so neither is proven; both are kept because they are harmless.
- Showing hard organs more often (006) did not help the ureter (0.282 to 0.291) and cost easy organs
  about 0.02 each. Not adopted.
- Resolution is not the limit: even a perfect model with the current output map could reach 0.97+ on
  the thinnest organs (see `docs/decisions.md`).

## Confidence ("unsure") findings for run 005 (validation)
- Pixels the model gives 0.5 or more are 90 to 95% correct for most organs (ureter 79%, vesicular
  glands 58%). Pixels given 0.2 to 0.5 are only about 45 to 56% correct, so a hatched "unsure" band
  is meaningful.
- But most missed pixels are confident misses: 65% of true ureter pixels, 49% of vesicular glands,
  44% of inferior mesenteric artery and 40% of stomach get a probability under 0.2. An "unsure" band
  cannot flag omissions, so the tool must say that these organs are often missed.

## Known problems
- Over-painting: the first model painted organs that are not there on about 57% of such pictures;
  runs 002 to 006 cut this to about 11%, at the cost of more missed organs.
- Thin or ambiguous structures are weak: the ureter scores about 0.28 to 0.30 in every run and is
  painted as nothing on about 20% of its pictures. Stomach and inferior mesenteric artery also lost
  recall. Hard-organ sampling and higher resolution were examined and did not explain or fix it.
- Very little evidence: only 3 validation operations, so scores swing by chance (single organs by
  0.05 to 0.09).
- One hospital, one type of operation (robot-assisted rectal resection). Behaviour elsewhere is untested.
- DSAD frames are sampled, not continuous video, so smoothing across frames cannot be tested on it.
- No qualified clinical review yet.

## Repository layout
- `src/` code: `prepare.py` (build the 640x512 copy), `dataset.py`, `preprocess.py`, `augment.py`,
  `sampling.py`, `losses.py`, `metrics.py`, `train.py`, `eval_table.py`, `threshold_sweep.py`,
  `sweep_stats.py`, `calibration.py`, `data.py`.
- `configs/` one YAML file per experiment.
- `splits/` the frozen split. Never edit it; make a new version instead.
- `tests/` automated tests (38 passing at the last check), including a leakage test that plants a
  leak on purpose to prove the alarm works.
- `docs/` `decisions.md` (running log of findings), `model_card.md` (draft).
- `dsad-NN-*.ipynb` the Kaggle notebooks, numbered in the order the work was done.
- `requirements.txt` package versions used on Kaggle.

## Reproducing (Kaggle, free T4 GPU)
1. Build the data copy (about 23 minutes, CPU): `python src/prepare.py --out /kaggle/working/dsad640`
2. Train (about 2.2 hours): `python -m src.train --config configs/<name>.yaml --shards <dir> --out <dir>`
3. Score on validation: `python -m src.eval_table --ckpt <dir>/last.pt --shards <dir> --out table.csv`,
   `python -m src.threshold_sweep --ckpt <dir>/last.pt --shards <dir> --name <run> --out sweep.csv`
   and `python -m src.calibration --ckpt <dir>/last.pt --shards <dir> --name <run> --out cal.csv`
4. Tests: `python -m pytest -q`
Training and scoring need a GPU. The scoring scripts refuse to read the test split.

## Licences and credits
- Code: see the LICENSE file (it covers the code only).
- Data: DSAD, CC BY 4.0. Cite: Carstens et al., "The Dresden Surgical Anatomy Dataset for abdominal
  organ segmentation in surgical data science", Scientific Data, 2023.
- Pretrained weights `nvidia/mit-b0` (SegFormer) are non-commercial; models fine-tuned from them
  inherit that restriction.
