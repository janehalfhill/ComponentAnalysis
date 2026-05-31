# Developer README

This project segments volcanic thin-section images, supports manual fine-tuning, and prepares grain crops for geologist labeling.

## Repo Areas

- `src/component_analysis/app/rock_image_visualizer.py`: canonical app/CLI implementation.
- `src/component_analysis/app/napari_review_tool.py`: canonical Napari review implementation.
- `src/component_analysis/ml/backend_pipeline.py`: classifier dataset/train/inference backend.
- `src/component_analysis/storage/minio_storage.py`: MinIO integration implementation.
- `src/component_analysis/imagegrains/`: packaged ImageGrains modules used by app/CLI.
- `rock_image_visualizer.py`: compatibility entrypoint wrapper at repo root.
- `app/rock_image_visualizer.py`: compatibility wrapper forwarding to root entrypoint.
- `app/napari_review_tool.py`: compatibility wrapper forwarding to packaged module.
- `rock_outputs/`: generated outputs per sample.
- `geology_dataset/`: geologist-facing dataset and labeling folders.

## Environment Setup (Windows PowerShell)

```powershell
cd C:\Python\ComponentryAnalysis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch first (pick one):

```powershell
# CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# OR CUDA 12.4
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

Then install project dependencies:

```powershell
pip install -r requirements.txt
```

## How To Run

### Launch desktop UI

```powershell
.\.venv\Scripts\python.exe .\rock_image_visualizer.py --ui
```

### Run from CLI (single image)

```powershell
.\.venv\Scripts\python.exe .\rock_image_visualizer.py `
  --image "C:\path\to\input_image.tif" `
  --output-dir ".\rock_outputs" `
  --debug
```

### Build geologist dataset from outputs

```powershell
.\.venv\Scripts\python.exe .\tools\dataset_tools\build_geologist_dataset.py `
  --outputs-root ".\rock_outputs" `
  --dataset-root ".\geology_dataset"
```

## Output Contract

For each sample in `rock_outputs/<sample_id>/`, the pipeline stores:

- segmentation and diagnostic overlays
- numbered overlays (for manual review/traceability)
- mask files (`.tif`)
- counts JSON (`03_counts/<sample_id>_rock_counts.json`)
- fine-tune artifacts in `04_finetune/`

`build_geologist_dataset.py` uses those outputs to create:

- `geology_dataset/unlabeled/<sample_id>/grain_XXXX*.png` crops
- `geology_dataset/review/manifest_unlabeled.csv`
- class folders under `geology_dataset/labeled/`

## Notes For Contributors

- Keep `rock_image_visualizer.py` as the primary stable entry point for end users.
- Avoid changing the geologist class folder names unless you also migrate existing labeled sets.
- `build_geologist_dataset.py` currently recreates `geology_dataset/unlabeled/` on each run.
- Prefer backward-compatible changes to output file naming because downstream review steps rely on it.

## ML Backend Architecture

The ML stack now lives in `src/component_analysis/ml/` and is split into a
small **core** of focused modules plus thin high-level wrappers:

```
src/component_analysis/ml/
├── core/
│   ├── config.py         TrainingConfig / OptimConfig / LossConfig dataclasses
│   ├── losses.py         soft-CE, focal-CE, label smoothing, class weights
│   ├── metrics.py        confusion, F1, ECE, Brier, reliability bins
│   ├── calibration.py    temperature scaling + per-class threshold tuning
│   ├── splits.py         sample-grouped train/val/holdout + group K-fold
│   ├── models.py         build_tabular_mlp / build_hybrid_resnet18
│   ├── data.py           image transforms, GrainImageDataset, TabularTensorDataset
│   ├── trainer.py        unified Trainer for tabular + image
│   └── predictor.py      TabularPredictor / HybridPredictor (single + ensemble + TTA)
├── artifact.py           safetensors + JSON sidecars + ONNX export
├── ensemble.py           K-seed CSV ensemble training + inference
├── training_utils.py     ModelEMA, cosine LR schedule, mixup helper
├── interpretability.py   Grad-CAM + saliency map utilities
├── model_fetch.py        download/cache the default released model
└── backend_pipeline.py   high-level entry points (delegate to core/)
```

The entry-point functions (`train_classifier_from_csv`,
`train_classifier_from_dataset`, `predict_from_csv_features`,
`predict_classes_from_checkpoint`) keep their public signatures, so the
Qt UI and existing scripts continue to work unchanged. Internally they
now delegate the training loop, calibration, threshold tuning, and
evaluation metrics to the modules under `core/`. New code should target
the `core/` API directly:

```python
from component_analysis.ml import (
    HybridPredictor, TabularPredictor,                  # inference
    fit_temperature, fit_per_class_thresholds,          # calibration
    grouped_split, grouped_kfold,                       # honest validation
    build_confusion, report_from_confusion,             # metrics
)
```

### Per-class decision thresholds (no more inference-time hacks)

Every newly trained model now writes a `per_class_thresholds` block into
`calibration.json`. Those thresholds are tuned on the validation set to
maximise macro-F1 and are picked up automatically by `TabularPredictor`,
`HybridPredictor`, and `predict_classes_from_checkpoint`. The old
hardcoded "free crystal rescue" heuristic has been removed — the
principled, data-driven thresholds replace it.

### Quick-look at any model: `scripts/evaluate.py`

Score any trained model against a labeled CSV and get a markdown report,
confusion matrix, and per-row predictions:

```powershell
.\.venv\Scripts\python.exe .\scripts\evaluate.py `
    --model rock_outputs\ml_backend\training\runs\csv_run_20260317_163012 `
    --csv .\Particle_features.csv
```

Output: `metrics.json`, `report.md`, `confusion_matrix.csv`, `predictions.csv`
written next to the model.

## ML Backend Training

### Train from the in-repo CSV alone (no images required)

The repo already ships `Particle_features.csv` (the VolcAshDB metadata: 11,808
particles, 33 numerical descriptors per particle, 4 main-type labels). That is
enough to train a tabular classifier end-to-end without the ~6,000 particle
PNGs that the image+CSV path needs. This makes the repo fully self-trainable
from a fresh clone.

```powershell
# Default 60-epoch run on the in-repo CSV
.\.venv\Scripts\python.exe .\scripts\train_from_csv.py

# Faster sanity run on CPU
.\.venv\Scripts\python.exe .\scripts\train_from_csv.py --epochs 8 --batch-size 256 --cpu
```

Outputs land in `rock_outputs/ml_backend/training/runs/csv_run_<timestamp>/`:

- `best_model.pt`        — trained tabular MLP checkpoint (self-contained:
  feature columns, scaler stats, class names, temperature)
- `metrics.json`         — per-epoch history, calibration (ECE + Brier),
  confusion matrix, dataset summary
- `split_manifest.json`  — which `sample_code`s went to train vs. val (no
  cross-slide leakage)

The script also updates `rock_outputs/ml_backend/training/latest_run.json`
so the rest of the app picks up the new checkpoint automatically.

Programmatic API equivalent:

```python
from pathlib import Path
from component_analysis.ml import train_classifier_from_csv, predict_from_csv_features

metrics = train_classifier_from_csv(
    metadata_csv=Path("Particle_features.csv"),
    run_dir=Path("rock_outputs/ml_backend/training/runs/csv_run_demo"),
    epochs=60,
)

# Inference: pass either a numpy array (n, 33) or a DataFrame whose columns
# include the names listed in the checkpoint's `feature_columns`.
import pandas as pd
df = pd.read_csv("Particle_features.csv", sep=";", header=2, dtype=str).head(10)
out = predict_from_csv_features(
    checkpoint_path=Path(metrics["checkpoint"]),
    features=df,
)
print(out["predicted_class"], out["confidence"])
```


### Train the image+morphology hybrid (when you do have the PNG crops)

```powershell
.\.venv\Scripts\python.exe .\scripts\train_image.py --device cuda --epochs 60

# With the modern accuracy levers turned on:
.\.venv\Scripts\python.exe .\scripts\train_image.py `
    --use-randaugment --mixup-alpha 0.2 --label-smoothing 0.05 --epochs 80
```

Per-class decision thresholds are tuned on the validation set and
written into `calibration.json` automatically — inference will pick them
up without any extra flags.

### What changed

- grouped train/val split by `sample_id` (prevents same-image leakage)
- dataset manifest generation (`dataset_manifest.json`)
- split manifest + split hash per run (`split_manifest.json`)
- class-imbalance handling (class weights + weighted sampler)
- transfer learning (`resnet18` pretrained) with warmup then full fine-tune
- train augmentations and deterministic val transforms
- early stopping + LR scheduler (`ReduceLROnPlateau`)
- richer metrics (`macro_f1`, per-class precision/recall/F1, confusion matrix)
- thresholded inference (low-confidence predictions route to `unlabeled`)
- run reproducibility fields (seed/config/split hash in `metrics.json`)
- run registry append file (`rock_outputs/ml_backend/training/registry.jsonl`)

### Main artifacts

Each training run writes to `rock_outputs/ml_backend/training/runs/run_<timestamp>/`:

- `best_model.pt`
- `metrics.json`
- `split_manifest.json`

Dataset build writes to `rock_outputs/ml_backend/training/datasets/dataset_<timestamp>/`:

- `dataset_summary.json`
- `dataset_manifest.json`
- `images/<class_name>/*.png`

### VolcAsh & geology-specific improvements

The pipeline now addresses domain-specific issues for volcanic ash particle classification:

1. **Sample-level split (no train/test leakage)**  
   VolcAsh filenames encode sample codes (e.g. `CIN-11-DB15_1_01_4_215_mf_5x_phi1phi2_LLtrmcn.png` → sample `CIN-11-DB15_1_01`). Train/val splits are by `sample_code`, not by individual particle, so particles from the same slide never appear in both train and test.

2. **Mixed-sample filtering (label noise reduction)**  
   When metadata has ambiguous labels (e.g. 60% juvenile, 40% lithic), the pipeline can exclude these rows via `exclude_mixed_samples=True` and `min_confidence_for_hard_label=0.75` in `build_ml_dataset_from_volcash_metadata`.

3. **Per-phi-bin training (scale consistency)**  
   Call `train_classifier_from_dataset(..., train_per_phi_bin=True)` to train separate models per phi bin (e.g. `phi0phi1`, `phi1phi2`). Models are saved under `run_dir/phi_bin_<name>/best_model.pt`.

4. **Hybrid CNN + morphology**  
   The model fuses ResNet image features with 33 morphological features from the CSV (shape, texture, color). This anchors learning in real geology rather than pure visual similarity.

5. **Interpretability (Grad-CAM, saliency)**  
   Use `component_analysis.ml.interpretability.save_interpretability_figure()` to generate Grad-CAM overlays and saliency maps. Verify the model focuses on vesicles/texture, not background.

### Segmentation eval report CLI (ImageGrains bridge)

You can now generate a scriptable segmentation evaluation report from ImageGrains:

```powershell
python -m imagegrains `
  --eval_img_dir "C:\path\to\images" `
  --eval_lbl_dir "C:\path\to\labels" `
  --eval_pred_dir "C:\path\to\predictions" `
  --eval_out_dir "C:\path\to\report_out" `
  --eval_id "run_001"
```

This writes:

- `<eval_id>_eval_res.pkl`
- `<eval_id>_summary.json`

## MinIO Storage Integration (Draft)

Automatic mode (recommended):

1. Copy `config/minio.local.example.json` to `config/minio.local.json`
2. Fill in endpoint/keys/bucket
3. Run the app normally; it auto-detects `config/minio.local.json` and enables MinIO sync

`config/minio.local.json` is git-ignored.

Alternative env var mode:

```powershell
$env:MINIO_ENDPOINT="127.0.0.1:9000"
$env:MINIO_ACCESS_KEY="minioadmin"
$env:MINIO_SECRET_KEY="minioadmin"
$env:MINIO_BUCKET="rock-segmentation"
$env:MINIO_SECURE="false"
$env:ROCK_MINIO_ENABLED="true"
$env:ROCK_MODEL_VERSION="baseline-v1"
# Optional DB sink:
# $env:ROCK_METADATA_POSTGRES_DSN="postgresql://user:pass@localhost:5432/rocks"
# Optional local metadata fallback file:
# $env:ROCK_METADATA_JSONL="C:\Python\ComponentAnalysis\rock_outputs\ml_backend\metadata_events.jsonl"
```

Safer secret option (instead of plain key env vars):

```powershell
$env:MINIO_ACCESS_KEY_FILE="C:\Python\ComponentAnalysis\secrets\minio_access_key.txt"
$env:MINIO_SECRET_KEY_FILE="C:\Python\ComponentAnalysis\secrets\minio_secret_key.txt"
```

Those `*_FILE` vars are supported by `minio_storage.py`.

Example integration pattern for `build_geologist_dataset.py`:

```python
from pathlib import Path
import psycopg
from minio_storage import (
    MinIOStorage,
    MinIOStorageError,
    build_metadata_record,
    load_minio_config,
)

storage = MinIOStorage(load_minio_config())

with psycopg.connect("postgresql://user:pass@localhost:5432/rocks") as conn:
    with conn.cursor() as cur:
        # imagine this loop runs where your sample artifacts are generated
        sample_id = "SF1_U1_L6_1_500mic_100xmag"
        crop_path = Path("geology_dataset/unlabeled") / sample_id / "grain_0001_n0001.png"

        try:
            object_path = storage.upload_file(
                local_path=crop_path,
                sample_id=sample_id,
                category="crops",
            )
        except MinIOStorageError as exc:
            # Backward compatible fallback: keep local file output even if MinIO fails
            print(f"MinIO upload failed, local file retained: {exc}")
        else:
            row = build_metadata_record(
                sample_id=sample_id,
                category="crops",
                object_path=object_path,
                segment_id=1,
                user_label=None,
                model_version="untrained",
            )
            cur.execute(
                '''
                INSERT INTO rock_artifacts
                    (sample_id, category, object_path, segment_id, user_label, model_version, created_at)
                VALUES
                    (%(sample_id)s, %(category)s, %(object_path)s, %(segment_id)s, %(user_label)s, %(model_version)s, %(created_at)s)
                ''',
                row,
            )
```

## Accuracy levers (training quality)

The trainers expose several modern small-data quality flags. All are
**opt-in** for back-compat, but the `scripts/train_from_csv.py` and
`scripts/train_ensemble_csv.py` CLIs default the safest ones (EMA +
cosine LR) ON.

### Recipes

**Quick win, low risk** (CSV trainer):

```powershell
python scripts\train_from_csv.py --epochs 100 --device cpu
# Already turns on: EMA (decay=0.999), cosine LR with 3-epoch warmup,
# soft-label rescue for mixed-confidence rows (no-op on the public CSV
# but ready for richer label sets), longer default training (100 epochs
# vs 60), 15-epoch early-stop patience.
```

**Full quality push** (CSV trainer):

```powershell
python scripts\train_from_csv.py `
    --epochs 200 --batch-size 256 `
    --label-smoothing 0.05 `
    --lr-schedule cosine --warmup-epochs 5 `
    --device cuda
```

**K-seed ensemble** (CSV trainer):

```powershell
python scripts\train_ensemble_csv.py --members 5 --epochs 100 --device cpu
```

The ensemble averages softmax probabilities from K independently-trained
models. Use 5-7 seeds for the best diversity-vs-cost trade-off.

### Per-flag reference

| Flag (CSV CLI) | Effect | Default | When to turn off |
|---|---|---|---|
| `--device {auto,cpu,cuda}` | Compute device. `cuda` errors out if no GPU. | `auto` | Never |
| `--no-ema` | Disable exponential moving average of weights. | EMA on (decay=0.999) | Almost never; EMA is virtually free quality |
| `--ema-decay 0.999` | EMA decay rate; higher = slower-moving shadow weights | `0.999` | Try `0.9995` for very long runs |
| `--lr-schedule {cosine,plateau}` | LR schedule | `cosine` | `plateau` only for very short runs (≤20 epochs) |
| `--warmup-epochs 3` | Linear warmup before cosine decay | `3` | Set to `0` for very short runs |
| `--label-smoothing 0.0` | Smooth one-hot targets toward uniform | `0.0` | Try `0.05`-`0.1` for noisy labels |
| `--no-soft-labels` | Drop mixed-confidence rows (legacy) | rescue on | Match old behavior bit-for-bit |

### Image-hybrid trainer flags (programmatic)

The image+CSV hybrid trainer (`train_classifier_from_dataset`) exposes
the same EMA/cosine flags plus image-specific ones:

| Param | Effect | Default | Notes |
|---|---|---|---|
| `device="auto"` | `cpu`, `cuda`, or `auto` | `auto` | |
| `use_ema=True` / `ema_decay=0.999` | EMA on weights + buffers | on | |
| `lr_schedule="plateau"` | `cosine` available | `plateau` | Image trainer kept legacy default until you opt in |
| `mixup_alpha=0.0` | MixUp blending strength | off | Try `0.2` for more regularization |
| `use_randaugment=False` | RandAugment in train transforms | off | `True` + `randaugment_magnitude=9` for stronger aug |
| `label_smoothing=0.0` | Soften one-hot targets | off | Try `0.05` |

### Test-Time Augmentation (TTA, image inference)

`predict_classes_from_checkpoint(..., tta_n=4)` runs each grain crop
through the model 4 times (identity + horizontal flip + 90° + 270°
rotations) and averages the softmax probabilities. Almost always +1-3
macro-F1 points at the cost of `tta_n`x inference time. Set `tta_n=8`
to add vertical flip + 180° rotation + flipped 90°/270° for the
maximum smoothing.

### Ensembling (CSV)

```python
from component_analysis.ml.ensemble import load_ensemble, predict_ensemble_csv

ens = load_ensemble("rock_outputs/ml_backend/training/runs/csv_ensemble_<id>")
probs = predict_ensemble_csv(ens, X_standardized, use_temperature=True)
```

**Honest caveat:** for a meaningful ensemble accuracy comparison, all
members should validate on the **same** held-out split. The ensemble
script trains each member with a different seed, which also changes the
sample-grouped train/val split in the current pipeline. To measure
ensemble lift cleanly, hold out a fixed test set up front and evaluate
each member + the ensemble on that fixed set.

## Modern model artifact format (safetensors + JSON sidecars)

As of schema v2 the trained models ship as a **directory of small files**
instead of a single `best_model.pt` pickle. This is the same layout that
Hugging Face / Mistral / Llama use, and it gives us:

- **Safety**: weights are stored in `safetensors`, a tensor-only container
  with no executable content. `torch.load` of a pickle would otherwise run
  arbitrary code from the file (CVE-class risk; this is exactly why
  `torch.load(weights_only=True)` is now the PyTorch default).
- **Inspectability**: every config / preprocessor stat / class label /
  calibration value is plain JSON. You can `git diff` it, open it in any
  language, and verify it without executing anything.
- **Cross-framework**: tabular models also ship a `model.onnx` so they can
  run in ONNX Runtime, on the web, on mobile, or in any non-PyTorch service
  with no PyTorch installed.
- **Deduplicable on a CDN**: small JSON files cache cheaply; only the
  ~45 MB `model.safetensors` is large.

### Directory layout

Each training run writes:

```text
runs/<run_id>/
  model.safetensors        weights only (safe, mmap, zero-copy load)
  config.json              architecture hyper-parameters
  preprocessor.json        feature columns + scaler stats + image normalize stats
  classes.json             label index -> name (and crystal subtype names for hybrid)
  calibration.json         temperature scaling + default confidence threshold
  training_config.json     reproducibility (seed, lr, batch_size, dataset hash, ...)
  metrics.json             per-epoch history, confusion matrix, ECE/Brier
  model_card.md            human-readable description (data, intended use)
  split_manifest.json      sample_codes per train/val/holdout (no leakage proof)
  model.onnx               (tabular only) cross-framework export
  best_model.pt            DEPRECATED legacy pickle, kept for back-compat
```

### Loading a model

```python
from component_analysis.ml.artifact import load_tabular_mlp, load_hybrid_resnet

# Auto-detects modern dir vs legacy .pt:
art = load_tabular_mlp("rock_outputs/ml_backend/training/runs/csv_run_20260508_125603")
# or:
art = load_tabular_mlp("rock_outputs/.../best_model.pt")

art.model.eval()
print(art.classes, art.calibration["temperature_main"])
```

The high-level `predict_from_csv_features` and `predict_classes_from_checkpoint`
functions accept both forms transparently.

### Converting a legacy `best_model.pt`

```powershell
.\.venv\Scripts\python.exe .\scripts\convert_legacy_checkpoint.py `
    --checkpoint .\rock_outputs\ml_backend\training\runs\external_run_20260317_163012\best_model.pt
```

The converter reads the pickle, writes the modern layout into the same
folder (`model.safetensors`, `config.json`, ...), and leaves the original
`.pt` untouched. The conversion is byte-identical at the tensor level
(verified by `tests/test_artifact_io.py` and
`scripts/_verify_safetensors_equivalence.py`).

### Release manifest (`config/model_release.json`)

Schema v2 supports a `files: [...]` array (multi-file model directory) and
keeps the v1 single-file URL under `legacy_v1.*` as a fallback. The
auto-fetcher (`component_analysis.ml.model_fetch.ensure_default_model`)
prefers v2 when populated and gracefully falls back to v1, so existing
users who already have the v1 release URL keep working through the
transition.

## Publishing the default classifier model

The repo intentionally does **not** check the `~45 MB` model checkpoint into
git (see `.gitignore`'s `rock_outputs/`). Instead we ship it as a GitHub
Release asset and download it on first launch via
`src/component_analysis/ml/model_fetch.py`.

Workflow when you have a new trained model you want to publish as the
default:

```powershell
# 1) Create a personal access token with "repo" scope:
#    https://github.com/settings/tokens
$env:GITHUB_TOKEN = "ghp_xxx"

# 2) Run the helper. It will:
#    - hash your local best_model.pt + class_catalog.json
#    - create (or reuse) the release tag on GitHub
#    - upload both files as release assets
#    - rewrite config/model_release.json with the new tag/URLs/SHA256
python scripts\publish_model_release.py `
    --tag model-v2 `
    --model rock_outputs\ml_backend\training\runs\<your_run_id>\best_model.pt `
    --catalog rock_outputs\ml_backend\class_catalog.json

# 3) Commit the updated manifest so users actually pick up the new model:
git add config/model_release.json
git commit -m "Publish model release model-v2"
git push
```

After step 3, every fresh clone of the repo will auto-download the new
model on first launch. Existing users with a different `best_model.pt`
already on disk are *not* clobbered: the auto-download only triggers when
the local file is missing or does not match the expected SHA256 in the
manifest.

You can dry-run the manifest update without publishing by passing
`--no-upload`. That regenerates `config/model_release.json` from the
local files only (useful when iterating).