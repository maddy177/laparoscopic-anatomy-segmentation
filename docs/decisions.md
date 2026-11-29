# Decisions so far
- Dataset: DSAD (colorectal), CC BY 4.0, Hugging Face repo nct-tso/dsad
- 32 surgeries, 11 anatomical structures; official train/validation/test split with a surgery_id column
- Start with the multi_organ config (about 2.1 GB, dense masks); single_organ (about 19 GB) comes later
- Deployment and public demo postponed; focus on model quality, per-class results and uncertainty
- Cross-dataset test later: CholecSeg8k on the shared classes (liver, abdominal wall)
