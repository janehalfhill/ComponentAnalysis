# Launch README (Windows PowerShell)

Use these commands in **Windows PowerShell** on a fresh PC.

## 1) Go to project folder

```powershell
cd C:\Python\ComponentAnalysis
```

## 2) Create virtual environment

```powershell
python -m venv .venv
```

## 3) Allow script activation for this shell only

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 4) Activate virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

## 5) Upgrade pip tools

```powershell
python -m pip install --upgrade pip setuptools wheel
```

## 6) Install PyTorch (choose one option)

### Option A: CPU-only

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Option B: NVIDIA GPU (CUDA 12.4)

```powershell
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

## 7) Install app requirements

```powershell
pip install -r requirements.txt
```

This installs the Python packages the app needs, including:

- `PySide6`
- `cellpose`
- `minio`

## 8) Set up MinIO config

Copy the example config:

```powershell
Copy-Item .\config\minio.local.example.json .\config\minio.local.json
```

Then edit `config\minio.local.json` and fill in the real values for:

- `endpoint`
- `access_key`
- `secret_key`
- `bucket_name`

For local MinIO on the same PC, a typical config looks like:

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

## 9) Install MinIO server (if not already installed)

The app auto-starts MinIO by launching:

```powershell
C:\Windows\System32\minio.exe
```

If that file does not exist, download and install it automatically:

```powershell
# Download latest MinIO for Windows
$minioUrl = "https://dl.min.io/server/minio/release/windows-amd64/minio.exe"
$targetPath = "C:\Windows\System32\minio.exe"

# Check if already exists
if (-not (Test-Path $targetPath)) {
    Write-Host "Downloading MinIO server..." -ForegroundColor Green
    Invoke-WebRequest -Uri $minioUrl -OutFile $targetPath
    Write-Host "MinIO installed to $targetPath" -ForegroundColor Green
} else {
    Write-Host "MinIO already exists at $targetPath" -ForegroundColor Yellow
}
```

**Note:** You may need Administrator privileges to write to `C:\Windows\System32\`. If the download fails, run PowerShell as Administrator.

**Alternative location:** If you prefer a different location, download to a custom path and set this before launching the app:

```powershell
# Download to custom location
$customPath = "C:\Tools\minio.exe"
Invoke-WebRequest -Uri $minioUrl -OutFile $customPath
$env:MINIO_EXE_PATH = $customPath
```

## 10) Launch the app

Use the repo-root entrypoint:

```powershell
python .\rock_image_visualizer.py --ui
```

## 11) What should happen on launch

**MinIO (optional shared storage)** is **off by default**. The app does not
autostart a local MinIO server, open the MinIO console, or wait on port 9000.
Local classification and training use files under `rock_outputs\` and the
published GitHub model release as usual.

To turn MinIO back on (team setup with `config\minio.local.json`):

```powershell
$env:ROCK_ENABLE_MINIO = "1"
# optional extras (after enabling):
# $env:ROCK_MINIO_AUTOSTART = "1"   # start local minio if not running (default when enabled)
# $env:ROCK_MINIO_OPEN_BROWSER = "1"  # open the web console on launch
python .\rock_image_visualizer.py --ui
```

On first launch (fresh PC, no model yet), the app:

- automatically downloads the published default classifier from
  `https://github.com/janehalfhill-gif/ComponentAnalysis/releases/download/<tag>/best_model.pt`
  into `rock_outputs\ml_backend\training\default\best_model.pt`
- verifies its SHA256 against `config\model_release.json` to make sure
  the file is intact
- creates a `latest_run.json` pointing at the downloaded checkpoint, so
  the **Model (optional)** field in the UI shows **(auto-detected)** with
  no manual configuration needed

When ``ROCK_ENABLE_MINIO=1`` and `config\minio.local.json` is valid (team setup), the app additionally:

- starts local MinIO automatically if needed (unless `ROCK_MINIO_AUTOSTART=0`)
- can open the MinIO browser UI if `ROCK_MINIO_OPEN_BROWSER=1`
- prefers a model published to MinIO over the default GitHub release
  (your team's freshly trained model wins)
- uploads ML backend shared artifacts during training/classification flows

Training artifacts are uploaded under:

- `images/__ml_backend/latest_run.json`
- `images/__ml_backend/best_model.pt`

To **disable** the auto-download (e.g. on an air-gapped machine where you
will copy the model manually):

```powershell
$env:ROCK_MODEL_AUTOFETCH = "0"
```

To **force a re-download** of the published default (e.g. after we publish
a new model release), just delete the file at
`rock_outputs\ml_backend\training\default\best_model.pt` and relaunch.

## 11b) Shared team dataset (VolcAshDB / particles)

To make the dataset usable by all users without committing large image files into git:

1. Launch app:

```powershell
python .\rock_image_visualizer.py --ui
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

- `rock_outputs\ml_backend\shared_dataset_registry.json`

You can copy this registry file (or set `ROCK_SHARED_DATASET_PATH`) on other machines so everyone trains on the same dataset path/version.

## 12) Next-time quick start

```powershell
cd C:\Python\ComponentAnalysis
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python .\rock_image_visualizer.py --ui
```

## Optional overrides

These are optional and should normally not be needed on a user PC:

```powershell
$env:ROCK_MINIO_AUTOSTART="true"
$env:ROCK_MINIO_OPEN_BROWSER="true"
$env:ROCK_MINIO_BACKFILL_ON_LAUNCH="true"
$env:ROCK_MINIO_BACKFILL_MAX_FILES="250"

# Optional path overrides
# $env:MINIO_EXE_PATH="C:\Windows\System32\minio.exe"
# $env:MINIO_DATA_DIR="C:\minio-data"
```