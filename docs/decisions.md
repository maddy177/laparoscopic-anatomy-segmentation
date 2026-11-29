# Decisions so far
- Dataset: DSAD (colorectal), CC BY 4.0, Hugging Face repo nct-tso/dsad
- 32 surgeries, 11 anatomical structures; official train/validation/test split with a surgery_id column
- multi_organ config is small (1,430 images, stomach subset, 7 organs, no ureter/vessels); used first to build the pipeline. single_organ (about 19.4 GB, one binary mask per image) is needed for all 11 classes and needs masked loss + streaming (disk is about 20.9 GB)
- Official split is by surgery: multi_organ has 15 / 3 / 5 surgeries in train / validation / test; leakage assertion passed. Validation has only 3 surgeries, so scores will be noisy
- Deployment and public demo postponed; focus on model quality, per-class results and uncertainty
- Cross-dataset test later: CholecSeg8k on the shared classes (liver, abdominal wall)
