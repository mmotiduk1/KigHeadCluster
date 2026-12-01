import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import photos
from .inference import Inference
from .models import local_model
from .store import set_meta

MODES = ("面壳优先", "完整头部", "原始图片")
HEAD_PROMPT = "an animegao kigurumi mask head. a costume head with an anime mask."
FACE_PROMPT = "a rigid anime costume face mask with painted eyes and mouth."


class Stopped(Exception):
    pass


class Control:
    def __init__(self):
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.ready.set()

    def checkpoint(self):
        while not self.ready.wait(.15):
            if self.stop.is_set():
                raise Stopped
        if self.stop.is_set():
            raise Stopped


def scan(db, root, control, log):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("请选择照片文件夹")
    found, errors = set(), []
    for path in photos.discover(root, errors.append):
        control.checkpoint()
        name = str(path)
        found.add(name)
        row = db.execute("SELECT * FROM photos WHERE path=?", (name,)).fetchone()
        try:
            stat = path.stat()
            stamp = stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
            if row and stamp == (row["size"], row["mtime"], row["ctime"]):
                if not row["active"]:
                    db.execute("UPDATE photos SET active=1 WHERE id=?", (row["id"],))
                continue
            sha = photos.digest(path)
            after = path.stat()
            if stamp != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise OSError("计算哈希时照片发生变化")
        except OSError as exc:
            log(f"{name}：{exc}")
            if row:
                db.execute("UPDATE photos SET active=0 WHERE id=?", (row["id"],))
            continue
        if row and row["sha"] != sha:
            for table in ("heads", "done", "detection"):
                db.execute(f"DELETE FROM {table} WHERE photo=?", (row["id"],))
        db.execute("""INSERT INTO photos(path,sha,size,mtime,ctime) VALUES(?,?,?,?,?)
                      ON CONFLICT(path) DO UPDATE SET sha=excluded.sha,size=excluded.size,
                      mtime=excluded.mtime,ctime=excluded.ctime,active=1""", (name, sha, *stamp))
    for error in errors:
        log(str(error))
    for row in db.execute("SELECT id,path FROM photos WHERE active=1"):
        if row["path"] not in found:
            db.execute("UPDATE photos SET active=0 WHERE id=?", (row["id"],))
    return len(found)


def detect_regions(image, ai):
    for box in ai.detect(image, HEAD_PROMPT, .28):
        crop = image.crop(box)
        faces = ai.detect(crop, FACE_PROMPT, .31)
        face = None
        if len(faces) == 1:
            x, y, u, v = faces[0]
            a, b, _, _ = box
            ratio = (u-x)*(v-y) / (crop.width*crop.height)
            if .10 < ratio < .92:
                face = (x+a, y+b, u+a, v+b)
        yield box, face


def model_signature(mode, feature, detector):
    if mode not in MODES:
        raise ValueError("未知识别模式")
    feature_path, feature_hash = local_model(feature)
    detector_path, detector_hash = (None, "") if mode == "原始图片" else local_model(detector)
    detection_key = f"grounding-v1:{detector_hash}"
    signature = f"dinov2-cls-patch-v1:{feature_hash}:{mode}:{detection_key}"
    return feature_path, detector_path, detection_key, signature


def prepare(db, row, image, mode, detection_key, ai):
    photo = row["id"]
    if mode == "原始图片":
        db.execute("""INSERT INTO heads(photo,kind)
                      SELECT ?,'original' WHERE NOT EXISTS
                      (SELECT 1 FROM heads WHERE photo=? AND kind='original')""", (photo, photo))
        return db.execute("SELECT * FROM heads WHERE photo=? AND kind='original'", (photo,))
    marker = db.execute("SELECT signature FROM detection WHERE photo=?", (photo,)).fetchone()
    if marker is None or marker["signature"] != detection_key:
        manual = db.execute("SELECT 1 FROM heads WHERE photo=? AND manual=1", (photo,)).fetchone()
        if not manual:
            candidates = list(detect_regions(image, ai))
            records = [(photo, "shell", json.dumps(box), json.dumps(face))
                       for box, face in candidates]
            db.execute("DELETE FROM heads WHERE photo=? AND kind!='original' AND gid NOT IN "
                       "(SELECT id FROM groups WHERE locked=1)", (photo,))
            db.execute("DELETE FROM heads WHERE photo=? AND kind!='original' AND gid IS NULL", (photo,))
            locked = {h["box"] for h in db.execute("SELECT box FROM heads WHERE photo=? AND kind='shell'", (photo,))}
            db.executemany("INSERT INTO heads(photo,kind,box,face) VALUES(?,?,?,?)",
                           [record for record in records if record[2] not in locked])
            if not candidates and not locked:
                db.execute("INSERT INTO heads(photo,kind) VALUES(?,'miss')", (photo,))
            db.execute("DELETE FROM done WHERE photo=?", (photo,))
        db.execute("INSERT OR REPLACE INTO detection VALUES(?,?)", (photo, detection_key))
    return db.execute("SELECT * FROM heads WHERE photo=? AND kind!='original' ORDER BY id", (photo,))


def run(db, root, mode, feature, detector, device, control, progress, log, memory,
        factory=Inference, limit=0):
    feature_path, detector_path, detection_key, signature = model_signature(mode, feature, detector)
    progress(0, 0, "扫描照片")
    scan(db, root, control, log)
    set_meta(db, "signature", signature)
    set_meta(db, "mode", mode)
    db.execute("DELETE FROM history")
    db.commit()
    rows = db.execute("""SELECT * FROM photos p WHERE active=1 AND NOT EXISTS
                         (SELECT 1 FROM done WHERE photo=p.id AND signature=?)
                         ORDER BY p.path LIMIT ?""", (signature, limit or -1)).fetchall()
    if not rows:
        progress(0, 0, "已复用全部特征缓存")
        return
    ai = factory(feature_path, detector_path, device, memory)
    start = time.monotonic()
    done = 0

    def load(row):
        try:
            path = Path(row["path"])
            before = path.stat()
            loaded = photos.image(path)
            after = path.stat()
            if any((s.st_size, s.st_mtime_ns, s.st_ctime_ns) !=
                   (row["size"], row["mtime"], row["ctime"]) for s in (before, after)):
                return None, "扫描后照片发生变化，请重新扫描"
            return loaded, None
        except (OSError, ValueError, photos.Image.DecompressionBombError) as exc:
            return None, str(exc)

    with ThreadPoolExecutor(max_workers=4) as loader:
        for offset in range(0, len(rows), 8):
            control.checkpoint()
            batch = rows[offset:offset+8]
            inputs, ids, complete = [], [], []
            for row, (image, error) in zip(batch, loader.map(load, batch)):
                control.checkpoint()
                if error:
                    log(f"{row['path']}：{error}")
                    if not db.execute("SELECT 1 FROM heads WHERE photo=?", (row["id"],)).fetchone():
                        db.execute("INSERT INTO heads(photo,kind) VALUES(?,'error')", (row["id"],))
                    continue
                db.execute("DELETE FROM heads WHERE photo=? AND kind='error'", (row["id"],))
                for head in prepare(db, row, image, mode, detection_key, ai):
                    field = "face" if mode == "面壳优先" else "box"
                    box = json.loads(head[field] or "null")
                    if head["kind"] not in ("shell", "original") or (mode == "面壳优先" and not box):
                        continue
                    inputs.append(image.crop(box) if box else image)
                    ids.append(head["id"])
                complete.append((row["id"], signature))
            control.checkpoint()
            encoded = list(ai.encode(inputs))
            if len(encoded) != len(ids):
                raise RuntimeError("特征数量与裁剪数量不匹配")
            db.executemany("INSERT OR REPLACE INTO features VALUES(?,?,?)",
                           ((head, signature, vector.tobytes()) for head, vector in zip(ids, encoded)))
            db.executemany("INSERT OR IGNORE INTO done VALUES(?,?)", complete)
            control.checkpoint()
            db.commit()
            done += len(batch)
            eta = int((time.monotonic()-start)*(len(rows)-done)/done)
            progress(done, len(rows), f"预计剩余 {eta} 秒")

