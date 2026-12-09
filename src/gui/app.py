"""Asynchronous desktop with a spacious image preview and readable result panels."""

import json
import sys
from pathlib import Path
from threading import Event

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from plate_recognition.inference import create_desktop_recognizer, load_image, save_result
from plate_recognition.preprocessing.predicted_crop import predicted_crop

from .style import STYLESHEET, panel


class ImageView(QLabel):
    def __init__(self, text):
        super().__init__(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(180, 100)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.original = None

    def show_pixels(self, bgr):
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        self.original = QPixmap.fromImage(
            QImage(
                rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888
            ).copy()
        )
        self.rescale()

    def reset(self, text):
        self.original = None
        self.clear()
        self.setText(text)

    def rescale(self):
        if self.original is not None:
            self.setPixmap(
                self.original.scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.rescale()


class InferenceWorker(QThread):
    loaded = Signal(int, object)
    completed = Signal(int, object, object)
    failed = Signal(int, str)
    progress = Signal(int, str)

    def __init__(self, job_id, path, recognizer, factory):
        super().__init__()
        self.job_id, self.path = job_id, path
        self.recognizer, self.factory = recognizer, factory
        self.stop = Event()

    def run(self):
        try:
            image = load_image(self.path)
            self.loaded.emit(self.job_id, image)
            if self.stop.is_set():
                return
            if self.recognizer is None:
                self.progress.emit(self.job_id, "正在加载YOLO、SVTR和Color模型…")
                self.recognizer = self.factory()
            if self.stop.is_set():
                return
            self.progress.emit(
                self.job_id, "正在进行大图分块识别…" if max(image.shape[:2]) > 960 else "正在识别…"
            )
            result = self.recognizer.recognize(image, cancelled=self.stop.is_set)
            if not self.stop.is_set():
                result["source_name"] = Path(self.path).name
                self.completed.emit(self.job_id, image, result)
        except InterruptedError:
            pass
        except Exception as error:
            self.failed.emit(self.job_id, str(error))


class MainWindow(QMainWindow):
    def __init__(self, *, factory=create_desktop_recognizer):
        super().__init__()
        self.setWindowTitle("车牌识别 · YOLO P2 / SVTR / Color")
        font = QFont()
        font.setFamilies(["Segoe UI", "Microsoft YaHei UI", "Noto Sans CJK SC"])
        font.setPointSize(12)
        self.setFont(font)
        self.setStyleSheet(STYLESHEET)
        self.setMinimumSize(1040, 640)
        available = self.screen().availableGeometry()
        self.resize(
            min(1560, int(available.width() * 0.94)), min(980, int(available.height() * 0.91))
        )
        self.factory, self.recognizer, self.worker = factory, None, None
        self.job_id, self.pending_close = 0, False
        self.image = self.result = None
        self.source = ImageView("打开JPEG、PNG或BMP图片")
        self.source.setObjectName("sceneView")
        self.source.setMinimumSize(300, 280)
        self.crop = ImageView("选择一块检测牌查看原生裁剪")
        self.crop.setObjectName("cropView")
        self.crop.setMinimumHeight(120)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["序号", "车牌号码", "颜色", "检测置信度", "状态"])
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(48)
        self.table.horizontalHeader().setMinimumSectionSize(42)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        for column, width in ((0, 48), (2, 64), (3, 100)):
            self.table.setColumnWidth(column, width)
        self.table.setMinimumHeight(144)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.currentCellChanged.connect(lambda row, *_: self.select_plate(row))
        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setMinimumHeight(130)
        self.status = QLabel("已配置随包模型。打开图片开始识别；首次加载模型需要一些时间。")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        self.open_button = QPushButton("打开图片…")
        self.open_button.setObjectName("openButton")
        self.cancel_button = QPushButton("取消")
        self.export_button = QPushButton("导出JSON…")
        self.cancel_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.open_button.clicked.connect(self.choose_image)
        self.cancel_button.clicked.connect(self.cancel)
        self.export_button.clicked.connect(self.export)
        heading = QVBoxLayout()
        heading.setSpacing(3)
        title = QLabel("车牌识别")
        title.setObjectName("windowTitle")
        subtitle = QLabel("打开图片，查看车牌号码与颜色")
        subtitle.setObjectName("subtitle")
        heading.addWidget(title)
        heading.addWidget(subtitle)
        toolbar = QHBoxLayout()
        toolbar.setSpacing(10)
        toolbar.addLayout(heading)
        toolbar.addStretch(1)
        for button in (self.open_button, self.cancel_button, self.export_button):
            button.setMinimumHeight(44)
            toolbar.addWidget(button)
        right = QWidget()
        right.setMinimumWidth(480)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(14)
        right_layout.addWidget(panel("识别结果", self.table), 3)
        right_layout.addWidget(panel("车牌裁剪", self.crop), 2)
        right_layout.addWidget(panel("识别详情", self.details), 2)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(14)
        split.addWidget(panel("原图预览", self.source))
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([900, 560])
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(16)
        layout.addLayout(toolbar)
        layout.addWidget(split, 1)
        layout.addWidget(self.status)
        self.setCentralWidget(central)

    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片 (*.jpg *.jpeg *.png *.bmp)"
        )
        if path:
            self.start_image(path)

    def start_image(self, path):
        if self.worker is not None:
            return
        self.result = self.image = None
        self.source.reset("正在读取图片…")
        self.table.setRowCount(0)
        self.crop.reset("等待识别结果")
        self.details.clear()
        self.export_button.setEnabled(False)
        self.job_id += 1
        self.open_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        worker = InferenceWorker(self.job_id, path, self.recognizer, self.factory)
        self.worker = worker
        worker.loaded.connect(self.accept_preview)
        worker.completed.connect(self.accept_result)
        worker.failed.connect(self.accept_error)
        worker.progress.connect(self.accept_progress)
        worker.finished.connect(self.worker_finished)
        worker.start()

    def accept_preview(self, job_id, image):
        if job_id == self.job_id:
            self.source.show_pixels(image)

    def accept_progress(self, job_id, message):
        if job_id == self.job_id:
            self.status.setText(message)

    def accept_error(self, job_id, message):
        if job_id == self.job_id:
            self.status.setText("识别失败：" + message)

    def accept_result(self, job_id, image, result):
        if job_id != self.job_id:
            return
        self.image, self.result = image, result
        overlay = image.copy()
        self.table.setRowCount(len(result["predictions"]))
        colors = {"blue": "蓝牌", "green": "绿牌", "yellow": "黄牌", "unknown": "未知"}
        for index, plate in enumerate(result["predictions"]):
            points = np.rint(plate["quad"]).astype(np.int32)
            cv2.polylines(overlay, [points], True, (0, 255, 0), 2)
            cv2.putText(
                overlay,
                str(index + 1),
                tuple(points[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            errors = [plate[k] for k in ("ocr_error", "color_error") if plate.get(k)]
            if plate.get("crop_geometry", {}).get("out_of_bounds"):
                errors.append("边缘含填充，请核对号码")
            values = [
                str(index + 1),
                plate.get("text") or "（未识别）",
                colors.get(plate.get("color"), "未知"),
                f"{plate['score']:.3f}",
                "；".join(errors) if errors else "完成",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column in (0, 2, 3):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if column == 1:
                    number_font = QFont(self.font())
                    number_font.setPointSize(15)
                    number_font.setBold(True)
                    item.setFont(number_font)
                if column == 4 and errors:
                    item.setForeground(QColor("#a16207"))
                item.setToolTip(value)
                self.table.setItem(index, column, item)
        self.source.show_pixels(overlay)
        if result["predictions"]:
            self.table.selectRow(0)
        else:
            self.crop.reset("未识别到有效车牌")
            self.details.setPlainText(json.dumps(result["failures"], ensure_ascii=False, indent=2))
        self.export_button.setEnabled(True)
        self.status.setText(
            f"识别完成：{len(result['predictions'])}块车牌，"
            f"{len(result['failures'])}个处理异常，用时{result['elapsed_seconds']:.2f}秒。"
        )

    def select_plate(self, row):
        if self.result is None or not 0 <= row < len(self.result["predictions"]):
            return
        plate = self.result["predictions"][row]
        try:
            rgb, _ = predicted_crop(self.image[..., ::-1].copy(), plate["quad"])
            self.crop.show_pixels(rgb[..., ::-1])
        except (ValueError, cv2.error) as error:
            self.crop.reset(str(error))
        color = {"blue": "蓝牌", "green": "绿牌", "yellow": "黄牌"}.get(plate.get("color"), "未知")
        dimensions = plate.get("crop_geometry", {}).get("dimensions", [])
        lines = [
            "号码：" + (plate.get("text") or "未识别"),
            "颜色：" + color,
            f"检测置信度：{plate['score']:.3f}（不是文字识别正确概率）",
        ]
        if len(dimensions) == 2:
            lines.append(f"原生车牌裁剪：{dimensions[0]} × {dimensions[1]} 像素")
        if plate.get("crop_geometry", {}).get("out_of_bounds"):
            lines.append("车牌区域超出原图，图外部分已填充；字符可能不完整，请核对号码。")
        for key, label in (("ocr_error", "文字识别"), ("color_error", "颜色识别")):
            if plate.get(key):
                lines.append(label + "异常：" + plate[key])
        self.details.setPlainText("\n".join(lines))

    def cancel(self):
        if self.worker is not None:
            self.worker.stop.set()
            self.job_id += 1
            self.cancel_button.setEnabled(False)
            self.status.setText("正在取消，等待当前图片处理结束…")

    def worker_finished(self):
        worker = self.worker
        if worker is None:
            return
        self.recognizer = worker.recognizer
        cancelled = worker.stop.is_set()
        self.worker = None
        worker.deleteLater()
        self.open_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if cancelled:
            self.status.setText("已取消，可打开另一张图片。")
        if self.pending_close:
            self.close()

    def export(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出新JSON文件", "recognition.json", "JSON (*.json)"
        )
        if path:
            try:
                save_result(self.result, path)
                self.status.setText("已导出：" + path)
            except Exception as error:
                QMessageBox.warning(self, "导出失败", str(error))

    def closeEvent(self, event):
        if self.worker is not None:
            self.pending_close = True
            self.cancel()
            event.ignore()
        else:
            event.accept()


def launch():
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
