import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRect, QSettings, QSize, QThread, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget,
    QListWidgetItem, QInputDialog, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from . import cluster, models, photos, pipeline, store
from .export import export

PAGE = 48
THUMB_SIZE = (144, 108)
CARD_SIZE = QSize(184, 166)


class Task(QThread):
    progress = Signal(int, int, str)
    log = Signal(str)
    memory = Signal(str)
    result = Signal(object)

    def __init__(self, action):
        super().__init__()
        self.action = action
        self.control = pipeline.Control()

    def run(self):
        try:
            self.result.emit(self.action(self))
        except pipeline.Stopped:
            self.log.emit("已停止。已提交的处理批次可续跑。")
        except Exception:
            self.log.emit(traceback.format_exc())


class CropCanvas(QWidget):
    def __init__(self, path, box):
        super().__init__()
        with BytesIO() as buffer:
            photos.image(path).save(buffer, format="PNG")
            self.pixmap = QPixmap()
            self.pixmap.loadFromData(buffer.getvalue())
        self.setMinimumSize(560, 420)
        self.box = box
        self.anchor = None

    def target(self):
        scaled = self.pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRect((self.width()-scaled.width())//2, (self.height()-scaled.height())//2,
                     scaled.width(), scaled.height())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#17212d"))
        rect = self.target()
        painter.drawPixmap(rect, self.pixmap)
        if self.box:
            x, y, u, v = self.box
            sx, sy = rect.width()/self.pixmap.width(), rect.height()/self.pixmap.height()
            painter.setPen(QPen(QColor("#ffbf57"), 3))
            painter.drawRect(QRect(round(rect.x()+x*sx), round(rect.y()+y*sy),
                                   round((u-x)*sx), round((v-y)*sy)))

    def point(self, event):
        pos = event.position()
        rect = self.target()
        return (max(0, min(self.pixmap.width(), round((pos.x()-rect.x())*self.pixmap.width()/rect.width()))),
                max(0, min(self.pixmap.height(), round((pos.y()-rect.y())*self.pixmap.height()/rect.height()))))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.anchor = self.point(event)

    def mouseMoveEvent(self, event):
        if self.anchor:
            a, b = self.anchor
            x, y = self.point(event)
            self.box = min(a, x), min(b, y), max(a, x), max(b, y)
            self.update()

    def mouseReleaseEvent(self, event):
        self.mouseMoveEvent(event)
        self.anchor = None


class Thumbnails(QObject):
    loaded = Signal(int, int, QImage, str)


def thumbnail(row, mode, *, original=False):
    im = photos.image(row["path"])
    if not original:
        raw = row["face"] if mode == "面壳优先" else None
        box = json.loads(raw or "null") or json.loads(row["box"] or "null")
        if box:
            im = im.crop(box)
    im.thumbnail(THUMB_SIZE)
    with BytesIO() as buffer:
        im.save(buffer, "PNG")
        return QImage.fromData(buffer.getvalue())


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kig Head Cluster")
        self.resize(1250, 790)
        self.settings = QSettings("Kig Head Cluster", "Kig Head Cluster")
        self.data = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "KigHeadCluster"
        self.db_path = None
        self.displayed_path = None
        self.job = None
        self.page = 0
        self.matches = None
        self.generation = 0
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.futures = []
        self.thumbs = Thumbnails()
        self.thumbs.loaded.connect(self.apply_thumb)
        self.items = {}
        self.buttons = []
        body = QWidget()
        self.setCentralWidget(body)
        outer = QVBoxLayout(body)
        title = QLabel("Kig Head Cluster")
        title.setObjectName("title")
        outer.addWidget(title)
        form = QGridLayout()
        outer.addLayout(form)
        self.root = self.path_row(form, 0, "照片文件夹")
        self.root.editingFinished.connect(lambda: self.guard(self.refresh))
        self.feature = self.path_row(form, 1, "DINOv2 模型目录")
        self.detector = self.path_row(form, 2, "Grounding DINO 目录")
        flow = QHBoxLayout()
        outer.addLayout(flow)
        self.model = self.combo(flow, ("Small", "Base", "Large"))
        self.mode = self.combo(flow, pipeline.MODES)
        self.device = self.combo(flow, ("自动", "CUDA", "CPU"))
        self.algorithm = self.combo(flow, ("HDBSCAN", "DBSCAN", "层次聚类"))
        self.minimum = self.spin(flow, "最小组", 2, 1000, 5)
        self.strictness = self.spin(flow, "严格度 %", 1, 99, 55)
        self.pca = self.spin(flow, "PCA 维数", 0, 1024, 0)
        self.limit = self.spin(flow, "抽样上限", 0, 100000, 0)
        flow.addStretch()
        actions = QHBoxLayout()
        outer.addLayout(actions)
        for label, callback in (("运行／续跑", self.run_pipeline), ("复用特征重新聚类", self.recluster),
                                ("质量与算法对比", self.compare), ("获取模型", self.get_model),
                                ("导出", self.do_export)):
            self.button(actions, label, callback)
        self.pause = self.button(actions, "暂停", self.pause_task, False)
        self.stop = self.button(actions, "停止", self.stop_task, False)
        self.pause.setEnabled(False)
        self.stop.setEnabled(False)
        self.bar = QProgressBar()
        self.status = QLabel("请选择照片文件夹和本地模型")
        self.memory = QLabel("")
        outer.addWidget(self.bar)
        info = QHBoxLayout()
        info.addWidget(self.status, 1)
        info.addWidget(self.memory)
        outer.addLayout(info)
        self.coverage = QLabel()
        self.coverage.setWordWrap(True)
        outer.addWidget(self.coverage)
        view = QHBoxLayout()
        outer.addLayout(view, 1)
        side = QVBoxLayout()
        view.addLayout(side)
        self.groups = QListWidget()
        self.groups.setMinimumWidth(215)
        self.groups.currentItemChanged.connect(self.change_group)
        side.addWidget(self.groups)
        gallery = QVBoxLayout()
        view.addLayout(gallery, 1)
        controls = QHBoxLayout()
        gallery.addLayout(controls)
        controls.addWidget(QLabel("缩略图"))
        self.preview = self.combo(controls, ("完整原图", "头壳裁剪"))
        self.preview.currentIndexChanged.connect(
            lambda: self.guard(self.populate) if self.db_path else None)
        self.buttons.append(self.preview)
        controls.addStretch()
        self.cards = QListWidget()
        self.cards.setViewMode(QListView.ViewMode.IconMode)
        self.cards.setResizeMode(QListView.ResizeMode.Adjust)
        self.cards.setMovement(QListView.Movement.Static)
        self.cards.setUniformItemSizes(True)
        self.cards.setGridSize(CARD_SIZE)
        self.cards.setIconSize(QSize(*THUMB_SIZE))
        self.cards.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.cards.itemDoubleClicked.connect(lambda _: self.crop(False))
        gallery.addWidget(self.cards, 1)
        edit = QHBoxLayout()
        outer.addLayout(edit)
        for label, callback in (("修正裁剪", lambda: self.crop(False)), ("添加另一头壳", lambda: self.crop(True)),
                                ("移动／拆分", self.move), ("合并分组", self.merge), ("重命名", self.rename),
                                ("锁定／解锁", self.lock), ("撤销", self.undo), ("以图搜图", self.search), ("搜索外部照片", self.search_external)):
            self.button(edit, label, callback)
        nav = QHBoxLayout()
        outer.addLayout(nav)
        self.button(nav, "上一页", lambda: self.navigate(-1))
        self.page_text = QLabel("")
        nav.addWidget(self.page_text)
        self.button(nav, "下一页", lambda: self.navigate(1))
        nav.addStretch()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(100)
        self.log.document().setMaximumBlockCount(1200)
        self.log.setPlaceholderText("任务日志")
        outer.addWidget(self.log)

    def restore_paths(self):
        for key, field in (("gallery", self.root), ("feature", self.feature), ("detector", self.detector)):
            value = self.settings.value(key, "", str)
            if value and Path(value).is_dir():
                field.setText(value)
        if self.root.text():
            self.guard(self.refresh)

    def button(self, layout, label, callback, managed=True):
        button = QPushButton(label)
        button.clicked.connect(lambda: self.guard(callback))
        layout.addWidget(button)
        if managed:
            self.buttons.append(button)
        return button

    @staticmethod
    def combo(layout, values):
        widget = QComboBox()
        widget.addItems(values)
        layout.addWidget(widget)
        return widget

    @staticmethod
    def spin(layout, label, minimum, maximum, value):
        layout.addWidget(QLabel(label))
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setValue(value)
        layout.addWidget(widget)
        return widget

    def path_row(self, form, row, label):
        field = QLineEdit()
        form.addWidget(QLabel(label), row, 0)
        form.addWidget(field, row, 1)
        button = QPushButton("浏览…")
        form.addWidget(button, row, 2)
        self.buttons.extend((field, button))

        def pick():
            path = QFileDialog.getExistingDirectory(self, label)
            if path:
                field.setText(path)
                if row == 0:
                    self.refresh()
        button.clicked.connect(lambda: self.guard(pick))
        return field

    def guard(self, callback):
        try:
            callback()
        except Exception as exc:
            self.log.appendPlainText(traceback.format_exc())
            QMessageBox.warning(self, "操作未完成", str(exc))

    def project(self):
        import hashlib
        if not self.root.text().strip():
            raise ValueError("请选择照片文件夹")
        root = Path(self.root.text()).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("请选择照片文件夹")
        key = hashlib.sha256(os.path.normcase(str(root)).encode()).hexdigest()[:24]
        self.db_path = self.data / "projects" / key / "library.sqlite3"
        return root, self.db_path

    def opts(self):
        return cluster.Parameters(self.algorithm.currentText(), self.minimum.value(),
                                  self.strictness.value()/100, self.pca.value())

    def start(self, action, refresh=True):
        if self.job:
            return
        self.job = Task(action)
        for button in self.buttons:
            button.setEnabled(False)
        self.groups.setEnabled(False)
        self.cards.setEnabled(False)
        self.pause.setEnabled(True)
        self.stop.setEnabled(True)
        self.bar.setRange(0, 0)
        self.status.setText("任务运行中")
        self.job.log.connect(self.log.appendPlainText)
        self.job.memory.connect(self.memory.setText)
        self.job.progress.connect(self.show_progress)
        self.job.result.connect(self.show_result)
        self.job.finished.connect(lambda: self.finish(refresh))
        self.job.start()

    def show_progress(self, done, total, message):
        self.bar.setRange(0, max(0, total))
        self.bar.setValue(done)
        self.status.setText(message)

    def show_result(self, result):
        if isinstance(result, tuple) and result[0] == 'model':
            _, model_type, path = result
            (self.detector if model_type == 'detector' else self.feature).setText(path)
            result = f'模型已缓存：{path}'
        if isinstance(result, tuple) and result[0] == 'search':
            self.matches = dict(result[1])
            self.page = 0
            self.populate()
            result = f'找到 {len(self.matches)} 条相似记录'
        if result:
            self.log.appendPlainText(str(result))
            self.status.setText(str(result).splitlines()[0])

    def finish(self, refresh):
        self.job.deleteLater()
        self.job = None
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        for button in self.buttons:
            button.setEnabled(True)
        self.groups.setEnabled(True)
        self.cards.setEnabled(True)
        self.pause.setText("暂停")
        self.pause.setEnabled(False)
        self.stop.setEnabled(False)
        if refresh:
            self.guard(self.refresh)

    def pause_task(self):
        if self.job.control.ready.is_set():
            self.job.control.ready.clear()
            self.pause.setText("继续")
        else:
            self.job.control.ready.set()
            self.pause.setText("暂停")

    def stop_task(self):
        self.job.control.stop.set()
        self.job.control.ready.set()
        self.status.setText("停止中，等待当前步骤结束")

    def run_pipeline(self):
        root, path = self.project()
        mode, device = self.mode.currentText(), self.device.currentText()
        feature, detector = self.feature.text(), self.detector.text()
        if not feature or (mode != "原始图片" and not detector):
            raise ValueError("请先选择所需的本地模型目录")
        options, limit = self.opts(), self.limit.value()

        def run(job):
            with store.connect(path) as db:
                pipeline.run(db, root, mode, feature, detector, device, job.control,
                             job.progress.emit, job.log.emit, job.memory.emit, limit=limit)
                cluster.recluster(db, options, job.control.checkpoint)
            return "处理完成"
        self.start(run)

    def recluster(self):
        _, path = self.project()
        options = self.opts()

        def run(job):
            with store.connect(path) as db:
                if not store.get_meta(db, "signature")[0]:
                    raise ValueError("请先运行特征提取")
                store.snapshot(db)
                cluster.recluster(db, options, job.control.checkpoint)
            return "重新聚类完成"
        self.start(run)

    def compare(self):
        _, path = self.project()
        options = self.opts()

        def run(job):
            with store.connect(path) as db:
                rows = cluster.feature_rows(db)
                total = db.execute("SELECT COUNT(*) FROM (" + store.visible(db) + ")").fetchone()[0]
            if not rows:
                return "暂无可用特征"
            matrix = cluster.vectors(rows)
            labels = [r["gid"] if r["gid"] is not None else -1 for r in rows]
            lines = ["当前分组：" + cluster.summarize(matrix, labels),
                     f"有可用特征 {len(rows)} / {total} 条当前视图记录。"]
            take = np.sort(np.random.default_rng(42).choice(len(rows), min(1500, len(rows)), replace=False))
            sample = matrix[take]
            lines.append(f"同一可复现抽样，共 {len(sample)} 条特征")
            for name in ("HDBSCAN", "DBSCAN", "层次聚类"):
                job.control.checkpoint()
                result = cluster.labels_for(sample, cluster.Parameters(
                    name, options.minimum, options.strictness, options.pca))
                lines.append(name + "：" + cluster.summarize(sample, result))
            return "\n".join(lines)
        self.start(run, refresh=False)

    def get_model(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("获取公开模型")
        form = QFormLayout(dialog)
        source, kind = QComboBox(), QComboBox()
        source.addItems(("Hugging Face", "ModelScope"))
        kind.addItems((*models.MODEL_IDS.keys(),))
        kind.setCurrentText(self.model.currentText())
        repo = QLineEdit(models.MODEL_IDS[kind.currentText()])
        revision = QLineEdit(models.REVISIONS[kind.currentText()])

        def update_revision():
            selected = kind.currentText()
            preset = (models.MODEL_IDS[selected], models.REVISIONS[selected])
            if source.currentText() == "ModelScope":
                preset = models.MODELSCOPE_PRESETS[selected]
            repo.setText(preset[0])
            revision.setText(preset[1])
        source.currentTextChanged.connect(update_revision)
        kind.currentTextChanged.connect(update_revision)
        destination = QLineEdit(str(self.data / "models"))
        for label, widget in (("来源", source), ("模型", kind), ("公开仓库 ID", repo),
                              ("固定版本或提交", revision), ("模型父目录", destination)):
            form.addRow(label, widget)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if not dialog.exec():
            return
        src, repo_id, rev = source.currentText(), repo.text().strip(), revision.text().strip()
        model_type = kind.currentText()
        import hashlib
        safe_name = hashlib.sha256(f"{src}:{repo_id}:{rev}".encode()).hexdigest()[:16]
        folder = Path(destination.text()) / safe_name

        def run(job):
            job.progress.emit(0, 0, "下载模型，速度由模型站点决定")
            def progress(done, total, message):
                job.progress.emit(int(100 * done / total), 100, message)
            result = models.download(src, repo_id, rev, folder, progress, job.control.checkpoint)
            return ("model", model_type, str(result))
        self.start(run, refresh=False)

    def do_export(self):
        root, path = self.project()
        parent = QFileDialog.getExistingDirectory(self, "选择导出父目录")
        if not parent:
            return
        copy = QMessageBox.question(self, "导出", "同时复制原始照片到新建分组目录？",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

        if copy and Path(parent).resolve().is_relative_to(root):
            raise ValueError("请选择图库外的目录，以免下次扫描导出的副本")

        def run(job):
            with store.connect(path) as db:
                result, count, errors = export(db, parent, copy)
            return f"导出 {count} 条记录，复制失败 {errors} 张\n{result}"
        self.start(run, refresh=False)

    def group_id(self):
        item = self.groups.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else -2

    def refresh(self):
        if not self.root.text():
            return
        _, path = self.project()
        gid = self.group_id() if path == self.displayed_path else -2
        self.matches = None
        self.groups.blockSignals(True)
        self.groups.clear()
        entries = [("全部", -2), ("待确认", None)]
        with store.connect(path) as db:
            counts = {r["gid"]: r["n"] for r in db.execute(
                "SELECT gid,COUNT(*) AS n FROM (" + store.visible(db) + ") GROUP BY gid")}
            signature = store.get_meta(db, "signature")[0]
            mode = store.get_meta(db, "mode")[0]
            if path != self.displayed_path and mode in pipeline.MODES:
                self.mode.setCurrentText(mode)
            feature_count, noise = db.execute("""
                SELECT COUNT(*), COUNT(CASE WHEN h.gid IS NULL THEN 1 END)
                FROM features f JOIN heads h ON h.id=f.head JOIN photos p ON p.id=h.photo
                WHERE p.active=1 AND f.signature=?
            """, (signature,)).fetchone()
            total = sum(counts.values())
            review = counts.get(None, 0)
            coverage = (f"{mode or '当前图库'} · 有特征 {feature_count}/{total} 条 · "
                        f"待确认 {review} 条（其中有特征但未分组 {noise} 条）")
            if mode == "面壳优先" and total and 2 * feature_count < total:
                coverage += "。面壳特征覆盖较低，可切换「完整头部」后运行。"
            self.coverage.setText(coverage)
            entries += [(f"{'🔒 ' if row['locked'] else ''}{row['name']}  ({counts.get(row['id'], 0)})",
                         row["id"]) for row in db.execute("SELECT * FROM groups ORDER BY id")]
        target = 0
        for index, (label, value) in enumerate(entries):
            item = QListWidgetItem(label, self.groups)
            item.setData(Qt.ItemDataRole.UserRole, value)
            if gid == value:
                target = index
        self.displayed_path = path
        self.groups.setCurrentRow(target)
        self.groups.blockSignals(False)
        self.page = 0
        self.populate()

    def change_group(self):
        self.matches = None
        self.page = 0
        self.guard(self.populate)

    def navigate(self, offset):
        self.page = max(0, self.page + offset)
        self.populate()

    def populate(self):
        _, path = self.project()
        gid = self.group_id()
        with store.connect(path) as db:
            mode = store.get_meta(db, "mode")[0]
            query = store.visible(db)
            args = ()
            if self.matches is not None:
                args = tuple(self.matches)
                query += " AND h.id IN (" + ",".join("?" for _ in args) + ")"
            elif gid != -2:
                query += " AND h.gid IS ?"
                args = (gid,)
            total = db.execute("SELECT COUNT(*) FROM (" + query + ")", args).fetchone()[0]
            last = max(0, (total-1)//PAGE)
            self.page = min(self.page, last)
            if self.matches is not None:
                found = {r["id"]: dict(r) for r in db.execute(query, args)}
                keys = list(self.matches)[self.page*PAGE:(self.page+1)*PAGE]
                rows = [found[key] for key in keys if key in found]
            else:
                rows = [dict(r) for r in db.execute(query + " ORDER BY h.id LIMIT ? OFFSET ?",
                                                   (*args, PAGE, self.page*PAGE))]
        self.page_text.setText(f"{self.page+1} / {last+1} 页 · {total} 条记录")
        for future in self.futures:
            future.cancel()
        self.futures = []
        self.generation += 1
        self.items.clear()
        self.cards.clear()
        original = self.preview.currentIndex() == 0
        for row in rows:
            head_id = row["id"]
            label = row["group_name"] or "待确认"
            if self.matches is not None:
                label += f" · {self.matches[head_id]:.3f}"
            elif row["kind"] in ("miss", "error") or (mode == "面壳优先" and row["face"] in (None, "null")):
                label += " · 待裁剪" if row["kind"] != "error" else " · 读取失败"
            item = QListWidgetItem(f"{Path(row['path']).name[:24]}\n{label}", self.cards)
            item.setSizeHint(CARD_SIZE)
            item.setData(Qt.ItemDataRole.UserRole, row)
            item.setToolTip(row["path"])
            self.items[head_id] = item
            self.futures.append(self.pool.submit(self.load_thumb, self.generation, row, mode, original))

    def load_thumb(self, generation, row, mode, original):
        try:
            result, error = thumbnail(row, mode, original=original), ""
        except Exception as exc:
            result, error = QImage(), str(exc)
        self.thumbs.loaded.emit(generation, row["id"], result, error)

    def apply_thumb(self, generation, head_id, image, error):
        if generation == self.generation and head_id in self.items:
            if error:
                self.log.appendPlainText(error)
            else:
                self.items[head_id].setIcon(QIcon(QPixmap.fromImage(image)))

    def selected(self):
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.cards.selectedItems()]

    def crop(self, add):
        rows = self.selected()
        if len(rows) != 1:
            raise ValueError("请选择一条照片记录")
        row = rows[0]
        dialog = QDialog(self)
        with store.connect(self.db_path) as db:
            mode = store.get_meta(db, "mode")[0]
        if mode == "原始图片":
            raise ValueError("请在完整头部或面壳优先模式下编辑裁剪")
        face_priority = mode == "面壳优先"
        dialog.setWindowTitle("拖动绘制" + ("面壳区域" if face_priority else "完整头部区域"))
        layout = QVBoxLayout(dialog)
        box = (json.loads(row["face"] or "null") if face_priority else None) or json.loads(row["box"] or "null")
        canvas = CropCanvas(row["path"], box)
        layout.addWidget(canvas)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if not dialog.exec():
            return
        if not canvas.box or min(canvas.box[2]-canvas.box[0], canvas.box[3]-canvas.box[1]) < 12:
            raise ValueError("请绘制至少 12 × 12 像素的区域")
        with store.connect(self.db_path) as db:
            store.crop_edit(db, row["id"], canvas.box, add=add, face_priority=face_priority)
        self.populate()

    def choose_group(self, *, exclude=None, extra=()):
        if not self.db_path:
            raise ValueError("请先选择图库")
        with store.connect(self.db_path) as db:
            entries = {f"{r['name']}  [#{r['id']}]": r["id"] for r in
                       db.execute("SELECT * FROM groups ORDER BY id") if r["id"] != exclude}
        entries.update(dict(extra))
        if not entries:
            raise ValueError("没有可用目标分组")
        label, ok = QInputDialog.getItem(self, "选择目标分组", "分组", list(entries), editable=False)
        return entries[label] if ok else False

    def move(self):
        rows = self.selected()
        if not rows:
            raise ValueError("请选择要移动的头壳记录")
        target = self.choose_group(extra=(("待确认", None), ("新建分组", -1)))
        if target is False:
            return
        with store.connect(self.db_path) as db:
            store.snapshot(db)
            if target == -1:
                target = store.group(db, manual=True)
            db.executemany("UPDATE heads SET gid=? WHERE id=?", ((target, r["id"]) for r in rows))
        self.refresh()

    def active_group(self):
        gid = self.group_id()
        if not gid or gid < 0:
            raise ValueError("请在左侧选择具体分组")
        return gid

    def merge(self):
        source = self.active_group()
        target = self.choose_group(exclude=source)
        if target is False:
            return
        with store.connect(self.db_path) as db:
            store.snapshot(db)
            db.execute("UPDATE groups SET locked=MAX(locked,(SELECT locked FROM groups WHERE id=?)) WHERE id=?",
                       (source, target))
            db.execute("UPDATE heads SET gid=? WHERE gid=?", (target, source))
            db.execute("DELETE FROM groups WHERE id=?", (source,))
        self.refresh()

    def rename(self):
        gid = self.active_group()
        name, ok = QInputDialog.getText(self, "重命名", "分组名称")
        if not ok or not name.strip():
            return
        with store.connect(self.db_path) as db:
            store.snapshot(db)
            db.execute("UPDATE groups SET name=?,manual=1 WHERE id=?", (name.strip(), gid))
        self.refresh()

    def lock(self):
        gid = self.active_group()
        with store.connect(self.db_path) as db:
            store.snapshot(db)
            db.execute("UPDATE groups SET locked=1-locked WHERE id=?", (gid,))
        self.refresh()

    def undo(self):
        _, path = self.project()
        with store.connect(path) as db:
            changed = store.undo(db)
        if changed:
            self.refresh()

    def search(self):
        selected = self.selected()
        _, path = self.project()
        with store.connect(path) as db:
            rows = cluster.feature_rows(db)
        if not rows:
            raise ValueError("暂无可搜索的特征")
        ids = {row["id"]: row for row in rows}
        if len(selected) == 1 and selected[0]["id"] in ids:
            vector = np.frombuffer(ids[selected[0]["id"]]["vector"], dtype="<f4")
            self.matches = dict(cluster.search(rows, vector))
            self.page = 0
            self.populate()
        else:
            raise ValueError("请选择一条已有特征的照片或头壳记录")

    def search_external(self):
        _, path = self.project()
        query, _ = QFileDialog.getOpenFileName(
            self, "选择查询图片", filter="照片 (*.jpg *.jpeg *.png *.webp *.bmp)")
        if not query:
            return
        with store.connect(path) as db:
            mode = store.get_meta(db, "mode")[0]
            expected = store.get_meta(db, "signature")[0]
        if not expected:
            raise ValueError("请先建立图库特征")
        feature, detector, device = self.feature.text(), self.detector.text(), self.device.currentText()

        def run(job):
            feature_path, detector_path, _, signature = pipeline.model_signature(mode, feature, detector)
            if signature != expected:
                raise ValueError("查询模型与图库特征版本不一致")
            ai = pipeline.Inference(feature_path, detector_path, device, job.memory.emit)
            img = photos.image(query)
            if mode == "原始图片":
                crops = [img]
            else:
                regions = list(pipeline.detect_regions(img, ai))
                boxes = (face if mode == "面壳优先" else head for head, face in regions)
                crops = [img.crop(box) for box in boxes if box]
                if not crops:
                    raise ValueError("查询图没有可用裁剪。可先导入图库并修正裁剪。")
            with store.connect(path) as db:
                rows = cluster.feature_rows(db)
            matches = {}
            for vector in ai.encode(crops):
                job.control.checkpoint()
                for head, score in cluster.search(rows, vector):
                    matches[head] = max(matches.get(head, -1), score)
            ordered = sorted(matches.items(), key=lambda pair: -pair[1])[:100]
            return ("search", ordered)
        self.start(run, refresh=False)

    def closeEvent(self, event):
        if self.job:
            self.stop_task()
            event.ignore()
        else:
            for key, field in (("gallery", self.root), ("feature", self.feature), ("detector", self.detector)):
                self.settings.setValue(key, field.text())
            self.pool.shutdown(wait=False, cancel_futures=True)
            event.accept()


def launch():
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Kig Head Cluster")
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QWidget {font-family: "Microsoft YaHei UI"; font-size: 13px;}
        QMainWindow {background:#edf2f7;}
        QLabel#title {font-size:26px; font-weight:700; color:#142d43; padding:8px;}
        QPushButton {padding:5px 10px; border:1px solid #aab9c7; border-radius:5px; background:white;}
        QPushButton:hover {background:#dcebf6;}
        QPushButton:disabled {color:#8a98a6;}
        QLineEdit,QListWidget,QPlainTextEdit {border:1px solid #b7c5d1; border-radius:4px; background:white;}
        QLineEdit {padding:4px;}
        QListWidget::item {padding:6px;}
        QListWidget::item:selected {background:#287795; color:white;}
    """)
    window = Window()
    window.show()
    window.restore_paths()
    return app.exec()

