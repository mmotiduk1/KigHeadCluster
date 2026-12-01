"""Repeatable synthetic load exercise. No private photos or model downloads."""
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from kig import cluster, pipeline, store


def main():
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        root = base / "synthetic"
        root.mkdir()
        photo = Image.new("RGB", (16, 16), "white")
        for index in range(10_000):
            photo.save(root / f"{index:05d}.bmp")
        with store.connect(base / "benchmark.db") as db:
            now = time.perf_counter()
            assert pipeline.scan(db, root, pipeline.Control(), print) == 10_000
            print(f"10000 files first scan: {time.perf_counter()-now:.2f}s")
            now = time.perf_counter()
            assert pipeline.scan(db, root, pipeline.Control(), print) == 10_000
            print(f"10000 files unchanged scan: {time.perf_counter()-now:.2f}s")
        rng = np.random.default_rng(42)
        centers = rng.normal(size=(40, 64))
        matrix = np.repeat(centers, 250, axis=0) + rng.normal(scale=.03, size=(10_000, 64))
        now = time.perf_counter()
        labels = cluster.labels_for(matrix.astype(np.float32), cluster.Parameters())
        print(f"10000x64 HDBSCAN: {time.perf_counter()-now:.2f}s; {len(set(labels)-{-1})} groups")
        assert len(set(labels)-{-1}) == 40


if __name__ == "__main__":
    main()

