"""Exercise offline model weights on generated geometry. See installation guide."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from kig import cluster, pipeline, store
from kig.inference import Inference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dinov2")
    parser.add_argument("detector")
    parser.add_argument("--device", choices=("CPU", "CUDA"), default="CPU")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    synthetic = Image.new("RGB", (360, 300), "#bfd0db")
    drawing = ImageDraw.Draw(synthetic)
    drawing.ellipse((102, 31, 260, 239), fill="#edd6bc", outline="#574d59", width=5)
    for offset in (0, 85):
        drawing.ellipse((123+offset, 93, 154+offset, 132), fill="#234761")
    drawing.arc((157, 151, 209, 190), 30, 150, fill="#a45161", width=4)
    ai = Inference(args.dinov2, args.detector, args.device, print)
    crops = [synthetic, synthetic.crop((100, 30, 262, 241))]
    vectors = np.vstack(list(ai.encode(crops)))
    assert vectors.shape == (2, 768) and np.isfinite(vectors).all()
    boxes = ai.detect(synthetic, pipeline.HEAD_PROMPT, .28)
    print(f"{args.device} DINOv2 {vectors.shape} finite values; Grounding DINO {len(boxes)} boxes")
    del ai
    with TemporaryDirectory() as directory:
        root = Path(directory) / "photos"
        root.mkdir()
        synthetic.save(root / "generated.png")
        with store.connect(Path(directory) / "test.db") as db:
            pipeline.run(db, root, "原始图片", args.dinov2, None, args.device, pipeline.Control(),
                         lambda *a: None, print, print)
            assert len(cluster.feature_rows(db)) == 1
            cluster.recluster(db, cluster.Parameters())
            assert cluster.feature_rows(db)[0]["gid"] is None
            print("Offline image → SQLite feature → review group: OK")


if __name__ == "__main__":
    main()

