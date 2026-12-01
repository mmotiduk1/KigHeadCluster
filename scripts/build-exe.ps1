param([string]$Python='.venv\Scripts\python.exe', [string]$Dist='dist', [switch]$SkipInstall)
$ErrorActionPreference='Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
[IO.Directory]::CreateDirectory((Join-Path $pwd "work")) | Out-Null
$pythonPath = (Resolve-Path -LiteralPath $Python).Path
if (-not $SkipInstall) {
    & $pythonPath -m pip install -r requirements-build.txt -c constraints-windows.txt
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $pythonPath -m PyInstaller --noconfirm --onedir --windowed --name KigHeadCluster --distpath $Dist --workpath work/pyinstaller --specpath work --paths (Get-Location).Path --collect-submodules transformers.models.dinov2 --collect-submodules transformers.models.grounding_dino --collect-submodules transformers.models.bert --collect-submodules transformers.models.swin --collect-data transformers --copy-metadata transformers --copy-metadata torch --copy-metadata torchvision --copy-metadata pillow --copy-metadata huggingface-hub --copy-metadata tokenizers --copy-metadata safetensors --copy-metadata numpy --copy-metadata regex --copy-metadata packaging --copy-metadata requests --copy-metadata filelock --copy-metadata tqdm --collect-data modelscope (Join-Path (Get-Location) 'main.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }



$package = Join-Path $Dist 'KigHeadCluster'
Copy-Item -LiteralPath LICENSE,THIRD_PARTY_NOTICES.md,PRIVACY.md -Destination $package
Copy-Item -LiteralPath docs -Destination $package -Recurse -Force
# Transformers auto registries import architecture configs dynamically.
& $pythonPath -c 'import importlib.util, pathlib, shutil, sys; root = pathlib.Path(importlib.util.find_spec("transformers").origin).parent / "models"; shutil.copytree(root, pathlib.Path(sys.argv[1]) / "_internal" / "transformers" / "models", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))' $package
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $pythonPath scripts/dependency-inventory.py $package
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }