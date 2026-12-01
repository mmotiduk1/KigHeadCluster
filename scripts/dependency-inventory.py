"""Record installed dependency versions and copy upstream license files."""
import argparse
from importlib.metadata import distributions
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    notices = root / "third-party-licenses"
    notices.mkdir(parents=True, exist_ok=True)
    installed = {}
    for distribution in distributions():
        name = distribution.metadata["Name"]
        installed.setdefault(name.lower(), distribution)
    with (root / "dependency-versions.txt").open("w", encoding="utf-8") as report:
        print(sys.version, file=report)
        for _, distribution in sorted(installed.items()):
            name = distribution.metadata["Name"]
            print(f"{name}=={distribution.version}", file=report)
            for file in distribution.files or ():
                lower = file.name.lower()
                if ".dist-info" not in str(file) and not name.lower().startswith(("torch", "pyside", "shiboken")):
                    continue
                if not lower.startswith(("license", "copying", "notice", "copyright", "third_party")):
                    continue
                actual = distribution.locate_file(file)
                if not actual.is_file():
                    continue
                target = notices / name / Path(*file.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(actual, target)
    for filename in ("LICENSE.txt", "LICENSE"):
        upstream = Path(sys.base_prefix) / filename
        if upstream.is_file():
            shutil.copyfile(upstream, notices / "Python-LICENSE.txt")
            break


if __name__ == "__main__":
    main()

