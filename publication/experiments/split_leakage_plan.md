# Supplementary analysis: file-level versus grouped splits (pre-registered)

**Question.** How much does a file-level random split, the protocol of a public Kaggle notebook on this dataset and of most published work on it, inflate the accuracy of the five frozen classifiers relative to the duplicate-aware grouped split, when data, labels, features and hyperparameters are held fixed?

**Scope and rules.**
- Development data only. No test image is read, no model is selected or changed, and no frozen artefact is written. Results go to `results/publication/` and are labelled "supplementary" in the paper.
- Files: the 521 kept development images and the 171 copy files (62 exact, 109 edited) whose kept representative is a development image: 692 files. Excluded files (14) and every test-side file (131 kept, 48 copies) are left out.
- Labels: each copy takes the final label of its representative (so the comparison measures leakage, not label noise).
- Features: the frozen common feature set `dinov3_vitb16@512/centre/cls+mean/flip`. Kept images come from the main cache; the 171 copies are extracted with the same code into a separate cache, `data/interim/publication/features/`. A harness check recomputes five kept images in that cache and requires bit-identical rows.
- Models: the five frozen S2 configurations (`configs/models/frozen/*.yaml`) through `ClassicalTrainer(config, seed=20261215)`, exactly as `train-classical` builds them (SVM calibrated as in the frozen run; calibration does not change the predicted class).
- Protocols, each 5 repeats × 5 folds, out-of-fold (OOF) accuracy pooled per repeat and averaged over repeats:
  - **K (harness check):** kept images only with the frozen folds. Must reproduce each model's frozen evidence (`evidence.acc_mean`) exactly; otherwise stop and investigate before using G or F.
  - **G (grouped):** all 692 files; each copy takes the fold of its representative from `results/data/split.csv` (`fold_r0`–`fold_r4`). Copies never cross folds.
  - **F (file-level):** all 692 files; `StratifiedKFold(n_splits=5, shuffle=True, random_state=20261216 + r)` for repeat r, ignoring duplicates (the inner calibration folds of the SVM also use one group per file).
- Outcomes: mean OOF accuracy (and SD over repeats) for G and F; the difference F − G per model; under F, accuracy on held-out files that do and do not have a same-photo relative (exact or edited copy, or their representative) in the training folds.
- Model-free count: over 1,000 random 80/20 file-level splits of all 885 raw files (seeds 0–999, like a `validation_split=0.2` split), the share of validation files that have a same-photo relative in the training part, and the share that have a same-group relative (same photo or same scene, the S1 split groups). Uses only `results/data/images.csv`.
- Budget: about 30 minutes (feature extraction for 171 images, 3 × 125 fits); the ceiling set for supplementary retraining was 1 hour.
- Reported whatever the outcome; nothing in the paper is chosen by it.

**Outcome (added after the run, 2026-12-12):** K reproduced all five frozen accuracies exactly; F − G = +3.2 to +7.2 points; 36.1 % of held-out files under F have a same-photo copy in training; random 80/20 splits: 35.3 % of validation files (23.7–47.5 %). 4.5 minutes, no test image read (`results/publication/split_leakage.json`).
