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

## ML Backend Training (v1)

The in-app classifier training flow now uses a shared backend in `ml_backend_pipeline.py`.
Use `rock_image_visualizer.py` as the canonical entrypoint.
`app/rock_image_visualizer.py` is a compatibility wrapper that forwards to the root entrypoint.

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