import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS photos(
 id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, sha TEXT NOT NULL,
 size INTEGER, mtime INTEGER, ctime INTEGER, active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS groups(
 id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, locked INTEGER NOT NULL DEFAULT 0,
 manual INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS heads(
 id INTEGER PRIMARY KEY, photo INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
 kind TEXT NOT NULL, box TEXT, face TEXT, manual INTEGER NOT NULL DEFAULT 0,
 gid INTEGER REFERENCES groups(id)
);
CREATE TABLE IF NOT EXISTS features(
 head INTEGER NOT NULL REFERENCES heads(id) ON DELETE CASCADE,
 signature TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY(head,signature)
);
CREATE TABLE IF NOT EXISTS done(
 photo INTEGER REFERENCES photos(id) ON DELETE CASCADE,
 signature TEXT NOT NULL, PRIMARY KEY(photo,signature)
);
CREATE TABLE IF NOT EXISTS detection(
 photo INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE, signature TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, state TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS head_photo ON heads(photo);
CREATE INDEX IF NOT EXISTS head_group ON heads(gid);
"""
ROWS = """
SELECT h.*, p.path, p.sha, g.name AS group_name, g.locked
FROM heads h JOIN photos p ON p.id=h.photo LEFT JOIN groups g ON g.id=h.gid
"""


@contextmanager
def connect(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        with db:
            yield db


def get_meta(db, key):
    return db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone() or (None,)


def set_meta(db, key, value):
    db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, value))


def group(db, name=None, manual=False):
    gid = db.execute("INSERT INTO groups(name,manual) VALUES(?,?)",
                     (name or "", manual)).lastrowid
    if not name:
        db.execute("UPDATE groups SET name=? WHERE id=?", (f"Head_{gid:04d}", gid))
    return gid


def snapshot(db):
    state = {}
    for table in ("groups", "heads", "features", "done"):
        values = [list(row) for row in db.execute(f"SELECT * FROM {table}")]
        if table == "features":
            for row in values:
                row[-1] = row[-1].hex()
        state[table] = values
    db.execute("INSERT INTO history(state) VALUES(?)", (json.dumps(state),))
    db.execute("DELETE FROM history WHERE id NOT IN (SELECT id FROM history ORDER BY id DESC LIMIT 5)")


def undo(db):
    row = db.execute("SELECT * FROM history ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return False
    state = json.loads(row["state"])
    for table in ("heads", "done", "groups"):
        db.execute(f"DELETE FROM {table}")
    for table in ("groups", "heads", "features", "done"):
        values = state[table]
        if not values:
            continue
        if table == "features":
            for value in values:
                value[-1] = bytes.fromhex(value[-1])
        placeholders = ",".join("?" for _ in values[0])
        db.executemany(f"INSERT INTO {table} VALUES({placeholders})", values)
    db.execute("DELETE FROM history WHERE id=?", (row["id"],))
    return True


def crop_edit(db, head_id, box, *, add=False, face_priority=True):
    head = db.execute("SELECT * FROM heads WHERE id=?", (head_id,)).fetchone()
    if head is None:
        raise ValueError("头壳记录已失效，请刷新图库")
    snapshot(db)
    encoded = json.dumps(box)
    if add and head["kind"] == "shell":
        db.execute("INSERT INTO heads(photo,kind,box,face,manual) VALUES(?,'shell',?,?,1)",
                   (head["photo"], encoded, encoded if face_priority else None))
    else:
        outer = json.loads(head["box"] or "null")
        face = json.loads(head["face"] or "null")
        if face_priority:
            face = box
            if not contains(outer, face):
                outer = face
        else:
            outer = box
            if not contains(outer, face):
                face = None
        db.execute("UPDATE heads SET kind='shell',box=?,face=?,manual=1 WHERE id=?",
                   (json.dumps(outer), json.dumps(face), head_id))
        db.execute("DELETE FROM features WHERE head=?", (head_id,))
    db.execute("DELETE FROM done WHERE photo=?", (head["photo"],))


def contains(outer, inner):
    return bool(outer and inner and outer[0] <= inner[0] and outer[1] <= inner[1]
                and outer[2] >= inner[2] and outer[3] >= inner[3])


def visible(db):
    mode = get_meta(db, "mode")[0]
    condition = "h.kind IN ('original','error')" if mode == "原始图片" else "h.kind!='original'"
    return ROWS + " WHERE p.active=1 AND " + condition
