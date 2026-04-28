# Launch README (Linux)

Use these commands in a **Linux shell** on a fresh machine.

## 1) Go to project folder

```bash
cd /home/<your-user>/Documents/GitHub/ComponentAnalysis
```

## 2) Create virtual environment

```bash
python3 -m venv .venv
```

## 3) Activate virtual environment

```bash
source .venv/bin/activate
```

## 4) Upgrade pip tools

```bash
python -m pip install --upgrade pip setuptools wheel
```

## 5) Install PyTorch (choose one option)

### Option A: CPU-only

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Option B: NVIDIA GPU (CUDA 12.4)

```bash
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

## 6) Install app requirements

```bash
pip install -r requirements.txt
```

This installs the Python packages the app needs, including:

- `PySide6`
- `cellpose`
- `minio`

## 7) Set up MinIO config

Copy the example config:

```bash
cp config/minio.local.example.json config/minio.local.json
```

Then edit `config/minio.local.json` and fill in the real values for:

- `endpoint`
- `access_key`
- `secret_key`
- `bucket_name`

For local MinIO on the same machine, a typical config looks like:

```json
{
  "endpoint": "127.0.0.1:9000",
  "access_key": "geo_user",
  "secret_key": "Segmentation!42",
  "bucket_name": "componentry-dataset",
  "secure": false,
  "region": null
}
```

## 8) Install MinIO server (if not already installed)

The app can autostart MinIO if the executable is available.

Install MinIO and make it executable:

```bash
wget https://dl.min.io/server/minio/release/linux-amd64/minio -O ~/minio
chmod +x ~/minio
```

Then either move it to a system path:

```bash
sudo mv ~/minio /usr/local/bin/minio
```

Or keep it in a custom location and export `MINIO_EXE_PATH`:

```bash
export MINIO_EXE_PATH="$HOME/minio"
```

If you prefer a custom data directory, set:

```bash
export MINIO_DATA_DIR="$HOME/minio-data"
```

## 9) Launch the app

From the repo root:

```bash
python rock_image_visualizer.py --ui
```

## 10) What should happen on launch

On first launch (fresh machine, no model yet), the app:

- automatically downloads the published default classifier from
  `https://github.com/janehalfhill-gif/ComponentAnalysis/releases/download/<tag>/best_model.pt`
  into `rock_outputs/ml_backend/training/default/best_model.pt`
- verifies its SHA256 against `config/model_release.json` to make sure
  the file is intact
- creates a `latest_run.json` pointing at the downloaded checkpoint, so
  the **Model (optional)** field in the UI shows **(auto-detected)** with
  no manual configuration needed

When `config/minio.local.json` is also valid (team setup), the app additionally:

- starts local MinIO automatically if needed
- opens the MinIO browser UI automatically
- prefers a model published to MinIO over the default GitHub release
  (your team's freshly trained model wins)
- uploads ML backend shared artifacts during training/classification flows

Training artifacts are uploaded under:

- `images/__ml_backend/latest_run.json`
- `images/__ml_backend/best_model.pt`

To **disable** the auto-download (e.g. on an air-gapped machine where you
will copy the model manually):

```bash
export ROCK_MODEL_AUTOFETCH=0
```

To **force a re-download** of the published default, delete the file at
`rock_outputs/ml_backend/training/default/best_model.pt` and relaunch.

## 10b) Shared team dataset (VolcAshDB / particles)

To make the dataset usable by all users without committing large image files into git:

1. Launch app:

```bash
python rock_image_visualizer.py --ui
```

2. In UI menu, go to:

`ML Backend -> Setup Shared Dataset for Team...`

3. Choose one of:
- `Use Local Folder` (recommended if you already have a network/shared folder)
- `Download from Figshare` (uses direct archive URL; can be edited in prompt)

**Important:** Select the folder that **directly contains** the particle images (`.png` files). VolcAshDB images are `.png`, not `.jpg`.

4. Then train from shared data:

`ML Backend -> Train from Shared Dataset`

App writes the shared dataset pointer to:

- `rock_outputs/ml_backend/shared_dataset_registry.json`

You can copy this registry file (or set `ROCK_SHARED_DATASET_PATH`) on other machines so everyone trains on the same dataset path/version.

## 11) Next-time quick start

```bash
cd /home/<your-user>/Documents/GitHub/ComponentAnalysis
source .venv/bin/activate
python rock_image_visualizer.py --ui
```

## Optional overrides

These are optional and should normally not be needed on a user machine:

```bash
export ROCK_MINIO_AUTOSTART="true"
export ROCK_MINIO_OPEN_BROWSER="true"
export ROCK_MINIO_BACKFILL_ON_LAUNCH="true"
export ROCK_MINIO_BACKFILL_MAX_FILES="250"

# Optional path overrides
# export MINIO_EXE_PATH="/usr/local/bin/minio"
# export MINIO_DATA_DIR="$HOME/minio-data"
```
