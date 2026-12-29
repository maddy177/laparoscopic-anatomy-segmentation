# Roadmap

Status as of December 2026. [x] done, [~] in progress, [ ] not started.

- [x] M0 Workflow: repository, Kaggle notebooks linked to GitHub, tests, README skeleton.
- [x] M1 Scope and data: DSAD chosen; facts verified; labels and flags inspected.
- [x] M2 Frozen split and dumb baselines: split file, leakage tests, floor scores (0.000 and 0.083).
- [x] M3 First real model: SegFormer-B0 fine-tuned; per-organ IoU on validation; checkpoints and resume tested.
- [~] M4 Diagnose and improve: failure images, per-operation breakdown and six logged experiments
      (runs 001 to 006) done. Resolution and hard-organ sampling were tried and ruled out for the ureter.
      Open: run 007 (SegFormer-B2 on the run 005 recipe).
- [~] M5 Uncertainty and abstaining: confidence reliability measured (an "unsure" band of 0.2 to 0.5 is
      meaningful) and a threshold rule drafted on validation. Open: fix final thresholds, the "unsure"
      display, and the smoothing test on continuous video.
- [ ] M6 Final evaluation: one run on the locked test split, per-organ results, cross-dataset test
      (CholecSeg8k, shared classes), honest limitations.
- [ ] M7 Demo and showcase: replay and quiz demo, README figures, finished model card, feedback
      from a medical reviewer.
- [ ] M8 (optional) Own annotations and a live-mode design; request to a medical institution for
      de-identified video (phased, far future).

## Exit criteria for the next milestones
- M4 done when: run 007 is logged and the ureter question is closed (either a change that helps, or a
  documented limit from the labels).
- M5 done when: per-organ thresholds and the "unsure" band are fixed on validation only, a
  coverage-versus-accuracy curve exists, and the effect of smoothing on flicker is measured.
- M6 done when: the test split has been scored exactly once with the final model and nothing was tuned on it.
- M7 done when: a student can try the demo in a browser, and its safety statement and model card are published.
