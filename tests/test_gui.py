import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class GuiTests(unittest.TestCase):
    def test_window_and_empty_gallery(self):
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from kig.gui import Window

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "photos"
            root.mkdir()
            window = Window()
            window.settings = QSettings(str(Path(folder) / "settings.ini"), QSettings.Format.IniFormat)
            window.data = Path(folder) / "data"
            window.root.setText(str(root))
            window.refresh()
            self.assertEqual("1 / 1 页 · 0 条记录", window.page_text.text())
            self.assertIn("Kig Head Cluster", window.windowTitle())
            window.close()
            app.processEvents()



    def test_pagination_and_thumbnail(self):
        from PIL import Image
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from kig.gui import CARD_SIZE, PAGE, THUMB_SIZE, Window
        from kig import store

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            photo = root / "generated.png"
            image = Image.new("RGB", (180, 300), "red")
            image.paste("blue", (0, 150, 180, 300))
            image.save(photo)
            window = Window()
            window.settings = QSettings(str(root / "settings.ini"), QSettings.Format.IniFormat)
            window.data = root / "data"
            window.root.setText(str(root))
            _, database = window.project()
            with store.connect(database) as db:
                db.execute("INSERT INTO photos(id,path,sha) VALUES(1,?,?)", (str(photo), "synthetic"))
                db.executemany("""INSERT INTO heads(id,photo,kind,box)
                                  VALUES(?,1,'shell','[0,0,180,150]')""",
                               ((i,) for i in range(1, PAGE+2)))
            window.refresh()
            self.assertEqual(PAGE, window.cards.count())
            self.assertEqual(CARD_SIZE, window.cards.gridSize())
            self.assertEqual(CARD_SIZE, window.cards.item(0).sizeHint())
            self.assertGreater(CARD_SIZE.height(), THUMB_SIZE[1] + 32)
            window.navigate(1)
            for future in window.futures:
                future.result(timeout=5)
            app.processEvents()
            self.assertEqual(1, window.cards.count())
            self.assertFalse(window.cards.item(0).icon().isNull())
            def bottom_pixel():
                preview = window.cards.item(0).icon().pixmap(*THUMB_SIZE).toImage()
                return preview.pixelColor(preview.width() // 2, preview.height() - 2)
            self.assertGreater(bottom_pixel().blue(), 200)
            window.preview.setCurrentIndex(1)
            for future in window.futures:
                future.result(timeout=5)
            app.processEvents()
            self.assertGreater(bottom_pixel().red(), 200)
            window.close()
            app.processEvents()