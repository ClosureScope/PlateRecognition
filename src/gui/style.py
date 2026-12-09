"""Presentation-only styling and containers for the desktop interface."""

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

STYLESHEET = """
QMainWindow { background: #f1f4f8; }
QWidget { color: #1e293b; font-size: 16px; }
QLabel#windowTitle { font-size: 27px; font-weight: 700; color: #14243b; }
QLabel#subtitle { font-size: 14px; color: #64748b; }
QFrame#card { background: #ffffff; border: 1px solid #dce3ed; border-radius: 12px; }
QLabel[role="sectionTitle"] { font-size: 16px; font-weight: 600; color: #334155; }
QLabel#sceneView { background: #eef2f7; color: #64748b; border-radius: 8px; }
QLabel#cropView { background: #eef3f9; color: #64748b; border-radius: 8px; }
QPushButton {
    background: #ffffff; color: #334155; border: 1px solid #ced8e5;
    border-radius: 8px; padding: 10px 19px; font-size: 16px; font-weight: 600;
}
QPushButton:hover { background: #edf3fc; border-color: #a8bddb; }
QPushButton:pressed { background: #dfeafb; }
QPushButton#openButton { background: #2563eb; border-color: #2563eb; color: #ffffff; }
QPushButton#openButton:hover { background: #1d4ed8; border-color: #1d4ed8; }
QPushButton#openButton:pressed { background: #1e40af; }
QPushButton:disabled { background: #f0f3f7; color: #9aa7b8; border-color: #e2e8f0; }
QPushButton#openButton:disabled { background: #bccce6; border-color: #bccce6; color: #f8fafc; }
QTableWidget {
    background: #ffffff; alternate-background-color: #f7f9fc;
    border: 0; gridline-color: #e9eef5; selection-background-color: #e7efff;
    selection-color: #163b78; font-size: 16px;
}
QTableWidget::item { padding: 7px 5px; border-bottom: 1px solid #e9eef5; }
QTableWidget::item:selected { background: #e7efff; color: #163b78; }
QHeaderView::section {
    background: #f3f6fa; color: #64748b; border: 0;
    border-bottom: 1px solid #dce3ed; padding: 10px 4px; font-size: 14px;
}
QTextEdit { background: #ffffff; border: 0; color: #475569; font-size: 16px; }
QLabel#status {
    background: #e8eef7; color: #475b76; border: 1px solid #dce5f1;
    border-radius: 8px; padding: 11px 15px; font-size: 14px;
}
QSplitter::handle { background: transparent; }
QSplitter::handle:hover { background: #cfdaea; border-radius: 3px; }
QScrollBar:vertical { background: #f5f7fa; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #c6d0de; min-height: 26px; border-radius: 5px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
"""


def panel(title, content):
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 16)
    layout.setSpacing(12)
    label = QLabel(title)
    label.setProperty("role", "sectionTitle")
    layout.addWidget(label)
    layout.addWidget(content, 1)
    return frame
