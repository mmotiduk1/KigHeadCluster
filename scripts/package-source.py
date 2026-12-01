"""Create the public source archive from an explicit allowlist."""
import argparse
from pathlib import Path
import zipfile

BASE = Path(__file__).resolve().parents[1]
FILE_NAMES = (
    ".gitignore", "main.py", "requirements.txt", "requirements-build.txt", "constraints-windows.txt", "LICENSE",
    "README.md", "PRIVACY.md", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md",
    "THIRD_PARTY_NOTICES.md", "TEST_REPORT.md", "Install-CPU.bat", "Install-NVIDIA.bat",
    "Check-Environment.bat", "Start-Kig-Head-Cluster.bat", ".github/workflows/test.yml",
    "docs/使用说明.md",
    "docs/发布指南.md",
    "kig/__init__.py",
    "kig/cli.py",
    "kig/cluster.py",
    "kig/export.py",
    "kig/gui.py",
    "kig/inference.py",
    "kig/models.py",
    "kig/photos.py",
    "kig/pipeline.py",
    "kig/store.py",
    "scripts/build-exe.ps1",
    "scripts/dependency-inventory.py",
    "scripts/install.ps1",
    "scripts/package-source.py",
    "tests/benchmark_10k.py",
    "tests/smoke_models.py",
    "tests/test_core.py",
    "tests/test_gui.py",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    files = [BASE / name for name in FILE_NAMES]
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x") as bundle:
        for path in sorted(files):
            if path.is_symlink() or not path.resolve().is_relative_to(BASE.resolve()):
                raise ValueError(f"不安全的发布路径：{path}")
            name = f"Kig-Head-Cluster-0.1.1/{path.relative_to(BASE).as_posix()}"
            entry = zipfile.ZipInfo(name, (2026, 12, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(entry, path.read_bytes())
    with zipfile.ZipFile(output) as bundle:
        assert bundle.testzip() is None
        print(f"{len(bundle.namelist())} files: {output}")


if __name__ == "__main__":
    main()

