# Model card (DRAFT: validation results only; the test split has not been used)

## Model
SegFormer-B0 (`nvidia/mit-b0`) fine-tuned to produce 11 output maps, one per abdominal structure:
abdominal wall, colon, inferior mesenteric artery, intestinal veins, liver, pancreas, small intestine,
spleen, stomach, ureter, vesicular glands. Input: one laparoscopic image resized to 640x512.
Output: for every pixel and structure, a likelihood from 0 to 1; a cut-off turns it into an outline.

## Intended use
Education and research: showing students where structures are in recorded laparoscopic images, and
studying how reliable such labelling is.

## Out of scope: do not use for
- guiding or deciding anything during real surgery, or any decision about a patient;
- use as a medical device;
- live use in an operating room;
- any commercial use (the starting weights are non-commercial).

## Training data
DSAD (CC BY 4.0): 7,889 training images from 21 robot-assisted rectal operations at one hospital;
one structure outlined per image plus weak presence flags. No patient data beyond this public dataset.

## Evaluation (validation split, 3 operations; test split not used)
See README.md for the run table. Best-documented configuration so far: run 004 (mean IoU about
0.55; mean false-alarm rate about 11% at threshold 0.5). Per organ it ranges from about 0.83
(abdominal wall) to about 0.30 (ureter). Differences under about 0.02 are within run-to-run noise.

## Known failure modes
- Misses thin or small structures, especially the ureter (painted as nothing on 19% to 27% of its
  pictures in runs 002 to 004), and structures at dark or edge-of-frame positions.
- Can still paint organs that are absent (about 11% of such pictures; abdominal wall about 24%).
- Confuses neighbouring organs of similar colour in some frames.
- Trained and checked on one hospital and one operation type; behaviour elsewhere is unknown.

## Ethical considerations
Labels come from the dataset authors. A clinician must review the labels and sample outputs before any
use with students. Outputs may be wrong and must never guide real surgery.

## Licences
Code: see LICENSE. Data: CC BY 4.0. Pretrained weights `nvidia/mit-b0`: non-commercial; the
fine-tuned model inherits this.
