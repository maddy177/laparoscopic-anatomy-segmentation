# Roadmap

Status as of December 2026. [x] done, [~] in progress, [ ] not started.

- [x] M0 Workflow: repository, Kaggle notebooks linked to GitHub, tests, README skeleton.
- [x] M1 Scope and data: DSAD chosen; facts verified; labels and flags inspected.
- [x] M2 Frozen split and dumb baselines: split file, leakage tests, floor scores (0.000 and 0.083).
- [x] M3 First real model: SegFormer-B0 fine-tuned; per-organ IoU on validation; checkpoints and resume tested.
- [~] M4 Diagnose and improve: failure images and per-operation breakdown done; five logged
      experiments (runs 001 to 005; 005 running). Open: ureter-focused work.
- [ ] M5 Uncertainty and abstaining: confidence output, coverage-versus-accuracy curve, "unsure"
      threshold chosen on validation, smoothing across video frames.
- [ ] M6 Final evaluation: one run on the locked test split, per-organ results, cross-dataset test
      (CholecSeg8k, shared classes), honest limitations.
- [ ] M7 Demo and showcase: replay and quiz demo, README figures, finished model card, feedback
      from a medical reviewer.
- [ ] M8 (optional) Own annotations and a live-mode design; request to a medical institution for
      de-identified video (phased, far future).

## Exit criteria for the next milestones
- M4 done when: the ureter has been tried with at least one targeted change and every experiment is logged.
- M5 done when: a curve of coverage against accuracy exists, per-organ thresholds are chosen on
  validation only, and the effect of smoothing on flicker is measured.
- M6 done when: the test split has been scored exactly once with the final model and nothing was tuned on it.
- M7 done when: a student can try the demo in a browser, and its safety statement and model card are published.
