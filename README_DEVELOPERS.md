# Developer README

This project segments volcanic thin-section images, supports manual fine-tuning, and prepares grain crops for geologist labeling.

## Repo Areas

- `rock_image_visualizer.py`: main app/CLI entry point (UI and batch/CLI processing).
- `app/napari_review_tool.py`: Napari add/delete correction tool.
- `tools/dataset_tools/build_geologist_dataset.py`: builds geologist labeling dataset from `rock_outputs`.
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
