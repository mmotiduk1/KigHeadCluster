import hashlib
import os
from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def discover(root, on_error=None):
    for directory, folders, files in os.walk(root, onerror=on_error):
        folders[:] = sorted(name for name in folders
                            if not Path(directory, name).is_symlink()
                            and not Path(directory, name).is_junction())
        for name in sorted(files):
            path = Path(directory, name)
            if path.suffix.lower() in EXTENSIONS and not path.is_symlink():
                yield path


def image(path):
    with Image.open(path) as original:
        return ImageOps.exif_transpose(original).convert("RGB")


def clip(box, size):
    x0, y0, x1, y1 = map(round, box)
    w, h = size
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def dedup(boxes, size, threshold=.55):
    selected = []
    for raw_box, score in sorted(boxes, key=lambda item: -item[1]):
        box = clip(raw_box, size)
        a, b, c, d = box
        area = (c - a) * (d - b)
        if min(c - a, d - b) < 12:
            continue
        for x, y, u, v in selected:
            intersection = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
            if intersection / (area + (u - x) * (v - y) - intersection) >= threshold:
                break
        else:
            selected.append(box)
    return selected

