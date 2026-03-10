# Launch README (Copy/Paste Commands)

Use these commands in **Windows PowerShell**.

## 1) Go to project folder

```powershell
cd C:\Python\ComponentryAnalysis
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

## 8) Launch the app (UI)

```powershell
python .\rock_image_visualizer.py --ui
```

## 9) Optional: launch the app from the `app` folder entry file

```powershell
python .\app\rock_image_visualizer.py --ui
```

## 10) Next-time quick start (after first install)

```powershell
cd C:\Python\ComponentryAnalysis
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python .\rock_image_visualizer.py --ui
```
