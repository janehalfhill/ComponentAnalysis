# Start MinIO server with custom credentials
# Run this script in PowerShell

$env:MINIO_ROOT_USER = "geo_user"
$env:MINIO_ROOT_PASSWORD = "Segmentation!42"
$logPath = "C:\Python\ComponentAnalysis\rock_outputs\_minio\startup.log"
New-Item -ItemType Directory -Force -Path ([System.IO.Path]::GetDirectoryName($logPath)) | Out-Null
if (Test-Path $logPath) { Remove-Item $logPath -Force -ErrorAction SilentlyContinue }

Write-Host "Starting MinIO server..." -ForegroundColor Green
Write-Host "Look for the 'WebUI:' line in the output below to find the console URL" -ForegroundColor Yellow
Write-Host ""
$ErrorActionPreference = "SilentlyContinue"

# Start MinIO (this will show the WebUI URL in the output)
& "C:\Windows\System32\minio.exe" server C:\minio-data 2>&1 | Tee-Object -FilePath $logPath -Append
