import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from kig import cluster, photos, pipeline, store
from kig.export import export
from kig.models import local_model


class FakeInference:
    loads = 0

    def __init__(self, *args):
        type(self).loads += 1

    def detect(self, image, prompt, threshold):
        if prompt == pipeline.FACE_PROMPT:
            return [(5, 5, 35, 35)]
        return [(0, 0, 44, 44), (48, 0, 92, 44)]

    def encode(self, images):
        for image in images:
            colors = np.asarray(image, dtype=np.float32).mean(axis=(0, 1))
            yield np.r_[colors, 1].astype("<f4")


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.root = self.parent / "图库"
        self.root.mkdir()
        self.model = self.parent / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text("{}")
        (self.model / "model.safetensors").write_bytes(b"synthetic")
        self.db_path = self.parent / "db.sqlite3"
        FakeInference.loads = 0

    def make(self, name, rgb):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (96, 64), rgb).save(path)
        return path

    def run_job(self, db, mode="面壳优先", **kwargs):
        pipeline.run(db, self.root, mode, self.model, self.model, "CPU",
                     kwargs.pop("control", pipeline.Control()), kwargs.pop("progress", lambda *a: None),
                     lambda *a: None, lambda *a: None, factory=FakeInference, **kwargs)

    def test_cache_multiple_heads_and_changed_file(self):
        first = self.make("子目录/照片.png", "red")
        self.make("02.BMP", "green")
        (self.root / "invalid.png").write_bytes(b"broken")
        with store.connect(self.db_path) as db:
            self.run_job(db)
            self.assertEqual(4, len(cluster.feature_rows(db)))
            self.assertEqual(5, len(db.execute(store.visible(db)).fetchall()))
            (self.root / "invalid.png").unlink()
            self.run_job(db)
            self.assertEqual(1, FakeInference.loads)
            Image.new("RGB", (96, 64), "blue").save(first)
            self.run_job(db)
            self.assertEqual(2, FakeInference.loads)
            self.assertEqual(4, len(cluster.feature_rows(db)))
            first.unlink()
            self.run_job(db)
            self.assertEqual(2, len(cluster.feature_rows(db)))
            self.run_job(db, mode="原始图片")
            self.assertEqual(1, len(db.execute(store.visible(db)).fetchall()))

    def test_resume_pause_stop_and_manual_crop(self):
        for i in range(11):
            self.make(f"{i:02}.png", "green")
        control = pipeline.Control()

        def stop_after_batch(done, total, message):
            if done == 8:
                control.stop.set()

        with self.assertRaises(pipeline.Stopped), store.connect(self.db_path) as db:
            self.run_job(db, control=control, progress=stop_after_batch)
        with store.connect(self.db_path) as db:
            self.assertEqual(16, len(cluster.feature_rows(db)))
            self.run_job(db)
            self.assertEqual(22, len(cluster.feature_rows(db)))
            head = cluster.feature_rows(db)[0]["id"]
            store.crop_edit(db, head, (2, 2, 31, 29))
            self.assertEqual(21, len(cluster.feature_rows(db)))
            self.assertTrue(store.undo(db))
            self.assertEqual(22, len(cluster.feature_rows(db)))
            self.assertEqual([], db.execute("PRAGMA foreign_key_check").fetchall())

    def test_safe_export_and_locked_group(self):
        image = self.make("多人.png", "red")
        sha = photos.digest(image)
        with store.connect(self.db_path) as db:
            self.run_job(db)
            a, b = cluster.feature_rows(db)
            g = store.group(db, "=HYPERLINK(<test>)")
            db.execute("UPDATE groups SET locked=1 WHERE id=?", (g,))
            db.execute("UPDATE heads SET gid=? WHERE id=?", (g, a["id"]))
            cluster.recluster(db, cluster.Parameters(minimum=3))
            self.assertEqual(g, cluster.feature_rows(db)[0]["gid"])
            destination, count, errors = export(db, self.parent, copy=True)
            self.assertEqual((2, 0), (count, errors))
            manifest = json.loads((destination / "分类.json").read_text(encoding="utf-8"))
            self.assertEqual(2, len({r["copy"] for r in manifest["records"]}))
            self.assertTrue(all(photos.digest(destination / r["copy"]) == sha for r in manifest["records"]))
            self.assertIn("&lt;test&gt;", (destination / "分类.html").read_text(encoding="utf-8"))
            self.assertIn("'=HYPERLINK", (destination / "分类.csv").read_text(encoding="utf-8-sig"))
            self.assertEqual(sha, photos.digest(image))
            image.write_bytes(b"changed")
            _, _, errors = export(db, self.parent, copy=True)
            self.assertEqual(2, errors)
            self.assertEqual(b"changed", image.read_bytes())

    def test_pause_resumes_at_checkpoint(self):
        control = pipeline.Control()
        control.ready.clear()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(control.checkpoint)
            try:
                self.assertFalse(future.done())
            finally:
                control.ready.set()
            self.assertIsNone(future.result(timeout=2))

    def test_model_integrity_and_detection_geometry(self):
        _, first = local_model(self.model)
        manifest = {p.name: photos.digest(p) for p in self.model.iterdir()}
        (self.model / "sha256-manifest.json").write_text(json.dumps(manifest))
        self.assertEqual(first, local_model(self.model)[1])
        (self.model / "model.safetensors").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            local_model(self.model)
        items = [((0, 0, 30, 30), .9), ((1, 1, 29, 29), .8), ((40, 0, 70, 30), .7)]
        self.assertEqual(2, len(photos.dedup(items, (80, 60))))

    def test_real_clustering_synthetic_vectors(self):
        rng = np.random.default_rng(81)
        center = np.eye(8)[:3]
        matrix = np.concatenate([x + rng.normal(0, .018, (30, 8)) for x in center]
                                + [np.eye(8)[[5, 6, 7]]])
        for method in ("HDBSCAN", "DBSCAN", "层次聚类"):
            with self.subTest(method=method):
                labels = cluster.labels_for(matrix, cluster.Parameters(method, 6, .6))
                groups = [set(labels[i:i+30]) - {-1} for i in (0, 30, 60)]
                self.assertTrue(all(len(group) == 1 for group in groups), labels)
                self.assertEqual(3, len(set.union(*groups)))
                self.assertGreaterEqual((labels[-3:] == -1).sum(), 2)
                self.assertIn("3 组", cluster.summarize(matrix, labels))

