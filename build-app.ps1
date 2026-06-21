# build-app.ps1
$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot

function Copy-Folder ($src, $dest) {
    if (Test-Path $src) {
        Write-Host "Copying folder from $src to $dest..." -ForegroundColor Cyan
        if (Test-Path $dest) {
            Remove-Item -Path $dest -Recurse -Force
        }
        New-Item -ItemType Directory -Path $dest -Force | Out-Null
        Copy-Item -Path "$src\*" -Destination $dest -Recurse -Force
    } else {
        Write-Error "Required source path not found: $src"
    }
}

function Test-RequiredPath ($path, $label) {
    if (!(Test-Path $path)) {
        Write-Error "Missing $label : $path"
    }
}

function Find-Cuda13Bin {
    $candidates = @(
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64",
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64",
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin\x64"
    )
    foreach ($c in $candidates) {
        if (Test-Path (Join-Path $c "cublas64_13.dll")) { return $c }
    }
    $cmd = Get-Command "cublas64_13.dll" -ErrorAction SilentlyContinue
    if ($cmd) { return Split-Path $cmd.Source }
    return $null
}

# ── Pre-flight checks ────────────────────────────────────────────
Write-Host "0. Pre-flight checks..." -ForegroundColor Green
Test-RequiredPath (Join-Path $ProjectRoot "server\.venv\Scripts\python.exe") "Python venv"
Test-RequiredPath (Join-Path $ProjectRoot "server\models\gemma-4-E2B-it-Q5_K_M.gguf") "Gemma GGUF model"
Test-RequiredPath (Join-Path $ProjectRoot "server\models\mmproj-BF16.gguf") "Gemma mmproj"
Test-RequiredPath (Join-Path $ProjectRoot "server\harrier_onnx\model.onnx") "Harrier ONNX model"
Test-RequiredPath (Join-Path $ProjectRoot "server\llama_cuda\ai-inference-engine.exe") "ai-inference-engine.exe"

# 1. Build Frontend
Write-Host "1. Building React frontend with Vite..." -ForegroundColor Green
Set-Location $ProjectRoot
npm run build
if ($LASTEXITCODE -ne 0) {
    Write-Error "Vite build failed with exit code $LASTEXITCODE"
}

# 2. Build Python Backend
Write-Host "2. Building Python backend with PyInstaller..." -ForegroundColor Green
Set-Location (Join-Path $ProjectRoot "server")

if (Test-Path "dist/ai-file-manager-service") {
    Remove-Item -Path "dist/ai-file-manager-service" -Recurse -Force -ErrorAction SilentlyContinue
}
if (Test-Path "build") {
    Remove-Item -Path "build" -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "Running PyInstaller..." -ForegroundColor Cyan
& .\.venv\Scripts\pyinstaller.exe --name ai-file-manager-service --onedir --clean --console -y --paths . --hidden-import fitz --hidden-import pypdf main.py
if ($LASTEXITCODE -ne 0) {
    Write-Error "PyInstaller failed with exit code $LASTEXITCODE"
}

$distBackend = "dist/ai-file-manager-service"

# 2a. Remove bundled MSVC runtime DLLs (force System32 fallback)
$msvcDlls = @("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll")
foreach ($dll in $msvcDlls) {
    $dllPath = "$distBackend/_internal/$dll"
    if (Test-Path $dllPath) {
        Write-Host "Removing bundled C++ runtime DLL $dll..." -ForegroundColor Cyan
        Remove-Item -Path $dllPath -Force
    }
}

# 2b. ONNX Runtime CUDA provider DLLs
$ortCapiPath = ".venv/Lib/site-packages/onnxruntime/capi"
if (Test-Path $ortCapiPath) {
    Write-Host "Copying ONNX Runtime CUDA DLLs..." -ForegroundColor Cyan
    Copy-Item -Path "$ortCapiPath\*.dll" -Destination "$distBackend/_internal" -Force
} else {
    Write-Error "ONNX Runtime capi path not found at $ortCapiPath"
}

# 2bb. pip nvidia CUDA 12 runtime DLLs (for Harrier embedding)
$nvidiaPath = ".venv/Lib/site-packages/nvidia"
if (Test-Path $nvidiaPath) {
    Write-Host "Copying pip NVIDIA CUDA DLLs..." -ForegroundColor Cyan
    Get-ChildItem -Path "$nvidiaPath\*\bin\*.dll" | ForEach-Object {
        Copy-Item -Path $_.FullName -Destination "$distBackend/_internal" -Force -ErrorAction SilentlyContinue
    }
} else {
    Write-Error "Pip NVIDIA packages not found at $nvidiaPath"
}

# 2c. CUDA 13 DLLs for llama-server (update source copy if toolkit available)
$cudaPath = Find-Cuda13Bin
if ($cudaPath) {
    Write-Host "Refreshing CUDA 13.x DLLs for llama_cuda from $cudaPath..." -ForegroundColor Cyan
    Copy-Item -Path "$cudaPath\cublas64_13.dll" -Destination "llama_cuda" -Force
    Copy-Item -Path "$cudaPath\cublasLt64_13.dll" -Destination "llama_cuda" -Force
    Copy-Item -Path "$cudaPath\cudart64_13.dll" -Destination "llama_cuda" -Force
} else {
    Write-Host "CUDA 13 toolkit not found; using existing llama_cuda DLLs." -ForegroundColor Yellow
}

# Copy AI assets + frontend into backend bundle
Write-Host "Copying AI models and server dependencies..." -ForegroundColor Cyan
Copy-Folder "llama_cuda" "$distBackend/llama_cuda"
Copy-Folder "models" "$distBackend/models"
Copy-Folder "harrier_onnx" "$distBackend/harrier_onnx"
Copy-Folder "../dist" "$distBackend/dist"

# 2d. Verify backend bundle integrity
Write-Host "2d. Verifying backend bundle..." -ForegroundColor Green
$requiredFiles = @(
    "$distBackend/ai-file-manager-service.exe",
    "$distBackend/_internal/onnxruntime_providers_cuda.dll",
    "$distBackend/_internal/cudnn64_9.dll",
    "$distBackend/_internal/cublas64_12.dll",
    "$distBackend/_internal/cudart64_12.dll",
    "$distBackend/llama_cuda/ai-inference-engine.exe",
    "$distBackend/llama_cuda/cublas64_13.dll",
    "$distBackend/models/gemma-4-E2B-it-Q5_K_M.gguf",
    "$distBackend/harrier_onnx/model.onnx"
)
foreach ($f in $requiredFiles) {
    Test-RequiredPath $f "ai-file-manager-service bundle file"
}
Write-Host "Backend bundle verification passed." -ForegroundColor Green

# 2e. GPU test on packaged ai-file-manager-service.exe
Write-Host "2e. GPU verification (packaged ai-file-manager-service.exe)..." -ForegroundColor Green
& .\.venv\Scripts\python.exe verify_gpu_build.py packaged
if ($LASTEXITCODE -ne 0) {
    Write-Error "GPU verification failed for packaged ai-file-manager-service.exe"
}

# 3. Package Electron application
Write-Host "3. Packaging Electron application..." -ForegroundColor Green
Set-Location $ProjectRoot

# Use release_build when release/ is locked by a running Electron instance.
$electronOut = "release"
try {
    npx electron-builder --win dir
    if ($LASTEXITCODE -ne 0) { throw "electron-builder exit $LASTEXITCODE" }
} catch {
    Write-Host "Primary output 'release' failed (often file lock). Retrying to release_build..." -ForegroundColor Yellow
    npx electron-builder --win dir --config.directories.output=release_build
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Electron builder failed with exit code $LASTEXITCODE"
    }
    $electronOut = "release_build"
}

# 4. Verify Electron package includes backend
Write-Host "4. Verifying Electron release..." -ForegroundColor Green
$releaseDir = Join-Path $ProjectRoot "$electronOut\win-unpacked"
$releaseBackend = Join-Path $releaseDir "resources\ai-file-manager-service\ai-file-manager-service.exe"
Test-RequiredPath $releaseBackend "packaged Electron ai-file-manager-service.exe"
$appExe = Get-ChildItem -Path $releaseDir -Filter "*.exe" | Select-Object -First 1
if (-not $appExe) {
    Write-Error "No application executable found in $releaseDir"
}

Write-Host ""
Write-Host "SUCCESS: Package ready at $electronOut\win-unpacked\" -ForegroundColor Green
Write-Host "  - $($appExe.Name)" -ForegroundColor Green
Write-Host "  - resources\ai-file-manager-service\  (Python AI server + models)" -ForegroundColor Green
Write-Host "  - GPU checks passed for Harrier (CUDA 12) and ai-inference-engine (CUDA 13)" -ForegroundColor Green
