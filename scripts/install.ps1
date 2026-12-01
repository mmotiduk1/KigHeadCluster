param([ValidateSet('cpu','cu126')][string]$Flavor='cpu')
$ErrorActionPreference='Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

function Run([string]$Program, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with $LASTEXITCODE" }
}

try {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    $python = $env:KIG_PYTHON
    if (-not $python -and (Test-Path -LiteralPath '.python\python.exe')) {
        $python = (Resolve-Path -LiteralPath '.python\python.exe').Path
    }
    if ($python) {
        Run $python @('-c','import sys; assert sys.version_info[:2] == (3,12) and sys.maxsize > 2**32')
    }
    if (-not $python -and (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
        try {
            $python = & '.venv\Scripts\python.exe' -c 'import sys; assert sys.version_info[:2] == (3,12) and sys.maxsize > 2**32; print(sys._base_executable)' 2>$null
            if ($LASTEXITCODE -ne 0 -or -not $python -or -not (Test-Path -LiteralPath $python)) {
                $python = $null
            }
        } catch {
            $python = $null
        }
    }
    if (-not $python -and $launcher) {
        try {
            $python = & $launcher.Source -3.12 -c 'import sys; assert sys.maxsize > 2**32; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -ne 0) { $python = $null }
        } catch {
            $python = $null
        }
    }
    if (-not $python) {
        $candidate = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
        if (-not (Test-Path -LiteralPath $candidate)) {
            $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
            if (-not $winget) { throw 'Install 64-bit Python 3.12 from python.org, then retry.' }
            Run $winget.Source @('install','--id','Python.Python.3.12','--exact','--source','winget',
                '--scope','user','--accept-package-agreements','--accept-source-agreements')
        }
        if (-not (Test-Path -LiteralPath $candidate)) { throw 'Python 3.12 path not found. Open a new terminal and retry.' }
        $python = $candidate
    }
    Run $python @('-m','venv','.venv')
    $env:PYTHONUTF8 = "1"
    $venv = (Resolve-Path '.venv\Scripts\python.exe').Path
    $index = if ($env:KIG_PIP_INDEX) { $env:KIG_PIP_INDEX } else { 'https://pypi.org/simple' }
    $torchIndex = if ($env:KIG_TORCH_INDEX) { $env:KIG_TORCH_INDEX } else { "https://download.pytorch.org/whl/$Flavor" }
    Run $venv @('-m','pip','install','--index-url',$index,'-r','requirements.txt','-c','constraints-windows.txt')
    Run $venv @('-m','pip','install','--index-url',$index,'-c','constraints-windows.txt','sympy','networkx','jinja2','setuptools')
    Run $venv @('-m','pip','install','--index-url',$torchIndex,'-c','constraints-windows.txt',"torch==2.7.1+$Flavor","torchvision==0.22.1+$Flavor")
    Run $venv @('main.py','check')
    if ($Flavor -eq 'cu126') {
        Run $venv @('-c','import torch; assert torch.cuda.is_available()')
    }
    Write-Host 'Installation complete. Run Start-Kig-Head-Cluster.bat.'
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
