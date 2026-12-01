import argparse
import os
import sys


def main():
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    parser = argparse.ArgumentParser(prog="Kig Head Cluster")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check")
    smoke = commands.add_parser("smoke-ui", help=argparse.SUPPRESS)
    smoke.add_argument("report")
    smoke.add_argument("--models", nargs=2, metavar=("DINOV2", "DETECTOR"))
    model = commands.add_parser("download")
    model.add_argument("source", choices=("Hugging Face", "ModelScope"))
    model.add_argument("repo")
    model.add_argument("revision")
    model.add_argument("destination")
    args = parser.parse_args()
    if args.command == "check":
        import importlib
        print(sys.version)
        failed = False
        for package in ("PIL", "numpy", "sklearn", "PySide6", "torch", "torchvision", "transformers"):
            try:
                module = importlib.import_module(package)
                print(package, getattr(module, "__version__", "OK"))
                if package == "torch":
                    available = module.cuda.is_available()
                    print("CUDA", module.version.cuda, module.cuda.get_device_name(0) if available else "CPU")
            except Exception as exc:
                failed = True
                print(package, str(exc))
        return int(failed)
    if args.command == "download":
        from .models import download
        print(download(args.source, args.repo, args.revision, args.destination))
        return 0
    if args.command == "smoke-ui":
        import tempfile
        from pathlib import Path
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from .gui import Window
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            window = Window()
            window.settings = QSettings(str(Path(temporary) / "settings.ini"), QSettings.Format.IniFormat)
            window.data = Path(temporary) / "cache"
            window.root.setText(temporary)
            window.refresh()
            window.show()
            app.processEvents()
            assert window.cards.count() == 0
            import torch
            import sklearn
            from transformers import AutoImageProcessor, AutoModel, AutoModelForZeroShotObjectDetection
            from modelscope.hub.snapshot_download import snapshot_download
            x = torch.ones((2, 2))
            assert (x @ x).sum().item() == 8
            lines = [f"Qt UI OK, torch {torch.__version__}, sklearn {sklearn.__version__}"]
            if args.models:
                import numpy as np
                from PIL import Image, ImageDraw
                from .cluster import Parameters, labels_for
                from .inference import Inference
                torch.set_num_threads(min(4, torch.get_num_threads()))
                image = Image.new("RGB", (320, 240), "gray")
                ImageDraw.Draw(image).ellipse((80, 20, 245, 220), fill="linen")
                ai = Inference(*args.models, "CPU", lambda _: None)
                matrix = np.stack(list(ai.encode([image, image.crop((80, 20, 245, 220))])))
                assert matrix.shape == (2, 768) and np.isfinite(matrix).all()
                ai.detect(image, "an anime costume mask.", .28)
                labels = labels_for(matrix, Parameters("DBSCAN", 2, .55))
                assert len(labels) == 2
                lines.append("Offline DINOv2, Grounding DINO and scikit-learn inference OK")
            Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
            window.close()
            app.processEvents()
        return 0
    from .gui import launch
    return launch()

