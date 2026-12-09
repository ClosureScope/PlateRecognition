"""Offscreen desktop interactions using injectable inference; no reference branch logic."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from plate_recognition.gui.app import MainWindow


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def pump(app, predicate):
    deadline = time.monotonic() + 10
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert predicate()


@pytest.mark.gui
@pytest.mark.parametrize("outside", [False, True])
def test_async_result_selection_export_and_cancel(app, tmp_path, monkeypatch, outside):
    class Engine:
        def recognize(self, image, cancelled):
            time.sleep(0.03)
            return dict(
                predictions=[
                    dict(
                        text="京B12345",
                        color="blue",
                        score=0.95,
                        quad=[[-2 if outside else 1, 1], [60, 1], [60, 25], [1, 25]],
                        crop_geometry=dict(out_of_bounds=outside),
                    )
                ],
                failures=[],
                elapsed_seconds=0.1,
            )

    window = MainWindow(factory=Engine)
    image = tmp_path / "多车.png"
    image.write_bytes(cv2.imencode(".png", np.zeros((40, 80, 3), np.uint8))[1].tobytes())
    window.show()
    window.start_image(image)
    assert not window.open_button.isEnabled()
    pump(app, lambda: window.worker is None)
    assert window.table.item(0, 1).text() == "京B12345"
    assert window.table.item(0, 2).text() == "蓝牌"
    window.select_plate(0)
    assert window.crop.original is not None
    assert ("填充" in window.table.item(0, 4).text()) is outside
    assert ("填充" in window.details.toPlainText()) is outside
    target = tmp_path / "结果.json"
    monkeypatch.setattr(
        "plate_recognition.gui.app.QFileDialog.getSaveFileName", lambda *args: (str(target), "JSON")
    )
    window.export()
    assert target.is_file()
    window.start_image(image)
    window.cancel()
    pump(app, lambda: window.worker is None)
    assert window.result is None and not window.export_button.isEnabled()
    assert window.open_button.isEnabled()
    window.close()


@pytest.mark.gui
def test_bad_image_does_not_leave_stale_result(app, tmp_path):
    window = MainWindow(factory=lambda: None)
    window.start_image(tmp_path / "missing.png")
    pump(app, lambda: window.worker is None)
    assert window.result is None and not window.export_button.isEnabled()
    assert "失败" in window.status.text()
    window.close()
