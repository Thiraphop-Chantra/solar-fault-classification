# Solar panel fault classification

Classifies photos of solar panels into six conditions: Bird-drop, Clean, Dusty, Electrical-damage,
Physical-Damage and Snow-Covered. Five classical algorithms (logistic regression, support vector
machine, neural network, decision tree and k-nearest neighbors) learn from DINOv3 image features,
a ConvNeXt-T CNN is fine-tuned on the pictures themselves, and two ensembles combine them.

The whole pipeline reruns from the raw pictures with one command, from frozen configs with fixed
seeds. Every choice (features, models, hyperparameters, the default model) was made on validation
before the test pictures were scored.

By ธีรภพ จันทรา and รัชพล พงษ์ไชยวรฤทธิ์. *Built with DINOv3.*

## Results

| Model | `--model` | Validation (5 × 5 CV) acc | Validation (5 × 5 CV) 95% CI | Validation (5 × 5 CV) BA | Test (131) acc | Test (131) 95% CI | Test (131) correct | Without leaks n = 127 | Without leaks n = 126 | McNemar (Holm p vs default) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ensemble CNN+MLP** (default) | `ens-cnn-mlp` | 91.7 | 89.6–93.9 | 91.8 | 91.6 | 86.0–96.1 | 120/131 | 91.3 | 91.3 | — |
| Ensemble CNN+MLP+LR | `ens-cnn-mlp-logreg` | 91.0 | 88.8–93.3 | 91.3 | 92.4 | 86.9–96.5 | 121/131 | 92.1 | 92.1 | 1.0 |
| MLP | `mlp` | 89.8 | 87.3–92.0 | 90.1 | 90.1 | 84.6–94.7 | 118/131 | 89.8 | 90.5 | 1.0 |
| CNN | `cnn` | 89.3 | 87.1–91.6 | 88.7 | 90.1 | 84.3–94.8 | 118/131 | 89.8 | 90.5 | 1.0 |
| SVM | `svm` | 89.3 | 87.0–91.6 | 88.6 | 93.9 | 88.8–97.7 | 123/131 | 93.7 | 93.7 | 1.0 |
| Logistic regression | `logreg` | 89.2 | 86.8–91.7 | 89.1 | 90.8 | 85.3–95.2 | 119/131 | 90.6 | 90.5 | 1.0 |
| k-NN | `knn` | 80.2 | 76.9–83.2 | 79.6 | 84.7 | 77.2–91.3 | 111/131 | 84.3 | 84.9 | 0.57 |
| Decision tree | `dtree` | 68.1 | 65.0–71.2 | 68.0 | 73.3 | 65.3–80.5 | 96/131 | 73.2 | 73.8 | < 0.001 |
| Attributes only (LR) | — | 60.7 | 56.6–64.7 | 58.7 | 64.9 | 55.8–73.8 | 85/131 | — | — | — |
| Majority class | — | 26.9 | 22.9–30.9 | 16.7 | 26.7 | 18.7–34.9 | 35/131 | — | — | — |

- **Validation**: out-of-fold mean of repeated grouped cross-validation on the training pictures.
  **Test (131)**: held-out pictures that no model was trained or tuned on.
  95% CI from a bootstrap over picture groups; BA is balanced accuracy.
- The default model (`ens-cnn-mlp`) was chosen on validation before the test set was opened. SVM
  scored highest on test, but the default was not changed after seeing test results.
- **Without leaks**: an independent audit found test pictures with a same-scene picture in the
  training set. The n = 127 column leaves those out; the n = 126 column also leaves
  out an unsure case. The headline numbers are the Test columns.
- **McNemar**: Holm-adjusted p value of each model against the default.
- The last two rows are baselines: logistic regression on file attributes and by-eye tags only,
  and always guessing the largest class.

## What is in this repository

- `src/solar_fault_classification/`: the whole pipeline behind one command, `solar-fault`: data
  audit, cleaning and split, features, the five algorithms, the CNN, ensembles, prediction and the
  one-time test evaluation
- `configs/`: the settings that pin the results, including the data-review decisions, the frozen
  model configs and `configs/models/manifest.yaml` with the SHA-256 of every model file
- `results/`: every table the code produced (data, tuning, validation, test, audit)
- `docs/frozen.md`: the frozen record of each model; `docs/licenses/`: third-party licence texts
- `tests/` and `audit/`: the test suite and the independent audit scripts
- `publication/solar-fault-classification-paper.pdf`: a paper on this project (not peer
  reviewed); `publication/experiments/` and `results/publication/`: the analyses added for it
  (below)

Not included: the dataset pictures (their source lists no licence), the trained models and the
pretrained weights. Decision numbers (D…) and stage numbers (S…) in the code comments, and the
commit ids in some records, refer to the project's working log and history, which are not
published.

## Running it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then in the repository
folder:

```bash
uv python install
uv sync --frozen --no-default-groups --group explain --group dev
uv run --no-sync pytest -q -m "not slow"
```

Tests that need the dataset pictures, the trained models or the pretrained weights skip themselves.

- Predict a folder of pictures (needs the trained models under `models/trained/` and the DINOv3
  weights under `models/pretrained/`):
  `uv run --no-sync solar-fault predict path/to/images --out predictions.csv`
- Rerun the whole pipeline: put the six class folders under
  `data/raw/solar-panel-images/Faulty_solar_panel/` and the two pretrained backbones
  (`dinov3_vitb16`, `convnext_tiny` in `configs/assets.yaml`) under `models/pretrained/`
  (`solar-fault fetch-assets --only KEY` downloads a pinned file and checks its SHA-256), then
  `uv run --no-sync solar-fault pipeline --out runs/rerun --feature-cache runs/rerun/feature-cache`.
  It checks every input first and stops before the test set.
- Results were produced on macOS on Apple silicon, the only platform where reruns are checked to be
  bit-identical; elsewhere add `--no-strict`.

## Analyses added for the paper

The paper
[*Duplicate-Aware Evaluation of Five Classical Classifiers on Self-Supervised Features for Solar-Panel Fault Images*](https://github.com/Thiraphop-Chantra/solar-fault-classification/blob/main/publication/solar-fault-classification-paper.pdf)
reports two analyses beyond the pipeline. Neither changes a model or a choice of the pipeline,
and neither reads a test picture.

- `publication/experiments/split_leakage.py` repeats the cross-validation of the five frozen
  classical models on 692 development files, the 521 kept pictures and
  171 exact or edited copies of them: once with every copy in the fold of its original, and
  once with folds drawn over files, so that copies of one photograph can sit on both sides. Its
  plan, committed before it ran, is `publication/experiments/split_leakage_plan.md`. It needs the
  pictures and the DINOv3 weights placed as for the pipeline, and reads the features of the
  development pictures from `data/processed/features/`, where `train-classical` writes them:

  ```bash
  uv run --no-sync solar-fault prepare-data --out runs/classical
  uv run --no-sync solar-fault train-classical --out runs/classical
  uv run --no-sync python publication/experiments/split_leakage.py
  ```

  The script itself took 4.5 minutes on CPU.
- `publication/experiments/extra_analyses.py` computes further statistics from the saved
  predictions and result tables alone: a paired bootstrap over picture groups on the test set,
  exact intervals of the default model's test recall per class and per maintenance action,
  intervals of the cross-validated accuracy differences, and an estimate of the same-scene test
  leaks the audit missed. It needs no pictures, models or weights:
  `uv run --no-sync python publication/experiments/extra_analyses.py`.
- `publication/experiments/environment.py` records the machine the results were produced on
  (macOS only).

Their outputs are in `results/publication/`.

## Data and licences

- Pictures: the Kaggle dataset
  [Solar Panel Images Clean and Faulty Images](https://www.kaggle.com/datasets/pythonafroz/solar-panel-images),
  whose licence is listed as unknown, so no picture is published here.
- The five algorithms use features from Meta's DINOv3 ViT-B/16
  (`timm/vit_base_patch16_dinov3.lvd1689m`) under the DINOv3 License
  ([text](https://github.com/Thiraphop-Chantra/solar-fault-classification/blob/main/docs/licenses/DINOv3-LICENSE.md)).
- The CNNs are fine-tuned from ConvNeXt-T (`timm/convnext_tiny.fb_in22k_ft_in1k`) under the
  Apache License 2.0 ([text](https://github.com/Thiraphop-Chantra/solar-fault-classification/blob/main/docs/licenses/Apache-2.0.txt)).
