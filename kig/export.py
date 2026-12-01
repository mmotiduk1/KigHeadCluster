import csv
import html
import json
import shutil
from datetime import datetime
from pathlib import Path

from .photos import digest
from .store import visible


def csv_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def export(db, parent, copy=False):
    parents = Path(parent).resolve(strict=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    destination = parents / f"Kig-Export-{stamp}"
    destination.mkdir(exist_ok=False)
    records, errors, copied = [], [], {}
    for row in db.execute(visible(db) + " ORDER BY h.gid,h.id"):
        path = Path(row["path"])
        name = row["group_name"] or "待确认"
        record = {"head_id": row["id"], "path": str(path), "sha256": row["sha"],
                  "group": name, "locked": bool(row["locked"]),
                  "box": json.loads(row["box"] or "null"),
                  "face": json.loads(row["face"] or "null"), "copy": ""}
        if copy:
            key = row["gid"], row["photo"]
            if key not in copied:
                folder = destination / "photos" / (f"Head_{row['gid']:04d}" if row["gid"] else "Review")
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / f"{row['photo']:07d}{path.suffix.lower()}"
                try:
                    with path.open("rb") as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
                    if digest(target) != row["sha"]:
                        raise OSError("文件与索引 SHA-256 不一致")
                except OSError as exc:
                    target.unlink(missing_ok=True)
                    errors.append(f"{path}：{exc}")
                    copied[key] = ""
                else:
                    copied[key] = target.relative_to(destination).as_posix()
            record["copy"] = copied[key]
        records.append(record)
    with (destination / "分类.json").open("x", encoding="utf-8") as output:
        json.dump({"records": records, "errors": errors}, output, ensure_ascii=False, indent=2)
    fields = ("head_id", "path", "sha256", "group", "locked", "box", "face", "copy")
    with (destination / "分类.csv").open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        writer.writerows([csv_safe(record[field]) for field in fields] for record in records)
    with (destination / "分类.html").open("x", encoding="utf-8") as output:
        output.write('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                     '<title>Kig Head Cluster 分类报告</title>'
                     '<style>body{font:16px system-ui;margin:2rem;background:#f3f6fa}'
                     'table{background:white;border-collapse:collapse}td,th{padding:.5rem;'
                     'text-align:left;border-bottom:1px solid #ddd}</style>'
                     '<h1>Kig Head Cluster 分类报告</h1><table>'
                     '<tr><th>分组</th><th>头壳记录</th><th>原始路径</th><th>裁剪</th><th>副本</th></tr>')
        for record in records:
            cells = (record["group"], record["head_id"], record["path"], record["face"] or record["box"],
                     record["copy"])
            output.write("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in cells) + "</tr>")
        output.write("</table>")
        if errors:
            output.write("<h2>复制失败</h2><ul>" + "".join(f"<li>{html.escape(error)}</li>" for error in errors) + "</ul>")
        output.write("</html>")
    return destination, len(records), len(errors)

