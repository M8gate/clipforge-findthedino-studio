"""Look and feel: refined Obsidian-Slate Studio dark theme.

Note: Base font is set via QApplication.setFont() in __main__.py (NOT via a `*` QSS selector),
so custom programmatic fonts (like FontsDialog's 34px live font preview) render accurately."""
from __future__ import annotations

BG = "#0A0B0F"
RAIL = "#0E1017"
PANEL = "#13161F"
PANEL2 = "#191D29"
RAISED = "#222738"
BORDER = "#272D40"
BORDER_HI = "#3A425E"
TEXT = "#ECEEF5"
MUTED = "#8B93AB"
SUBTLE = "#5B637A"
ACCENT = "#7C5CFF"
ACCENT_HI = "#967DFF"
ACCENT_SOFT = "#251E46"
CYAN = "#22D3EE"
HOT = "#FFE600"
GOOD = "#34D399"
WARN = "#FBBF24"
BAD = "#F87171"

CLIP_COLORS = {
    "video": "#4F6BFF",
    "image": "#14B8A6",
    "audio": "#22C55E",
    "music": "#0EA5E9",
    "voice": "#22C55E",
    "sfx": "#10B981",
    "text": "#F59E0B",
    "captions": "#FB923C",
    "fx": "#EC4899",
}

QSS = f"""
QMainWindow, QWidget#root {{ background: {BG}; color: {TEXT}; }}
QWidget {{ background: transparent; color: {TEXT}; }}
QToolTip {{
    background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER_HI};
    border-radius: 6px; padding: 5px 9px; font-size: 12px;
}}
QFrame#panel, QWidget#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#card {{ background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#nav {{ background: {RAIL}; border-right: 1px solid {BORDER}; }}
QFrame#topbar {{ background: {PANEL}; border-bottom: 1px solid {BORDER}; }}
QLabel#h1 {{ font-size: 21px; font-weight: 700; letter-spacing: -0.3px; }}
QLabel#h2 {{ font-size: 14px; font-weight: 700; }}
QLabel#muted, QLabel[muted="true"] {{ color: {MUTED}; }}
QLabel#pill {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 9px;
    padding: 2px 9px; color: {MUTED}; font-size: 11px; font-weight: 600;
}}
QLabel#pill_good {{
    background: rgba(52, 211, 153, 0.14); border: 1px solid rgba(52, 211, 153, 0.35);
    border-radius: 9px; padding: 2px 9px; color: {GOOD}; font-size: 11px; font-weight: 700;
}}
QLabel#pill_warn {{
    background: rgba(251, 191, 36, 0.14); border: 1px solid rgba(251, 191, 36, 0.35);
    border-radius: 9px; padding: 2px 9px; color: {WARN}; font-size: 11px; font-weight: 700;
}}
QLabel#pill_bad {{
    background: rgba(248, 113, 113, 0.14); border: 1px solid rgba(248, 113, 113, 0.35);
    border-radius: 9px; padding: 2px 9px; color: {BAD}; font-size: 11px; font-weight: 700;
}}
QLabel#pill_accent {{
    background: {ACCENT_SOFT}; border: 1px solid rgba(124, 92, 255, 0.45);
    border-radius: 9px; padding: 2px 9px; color: #C4B5FD; font-size: 11px; font-weight: 700;
}}
QPushButton {{
    background: {RAISED}; border: 1px solid {BORDER}; border-radius: 7px;
    padding: 6px 12px; font-weight: 500;
}}
QPushButton:hover {{ background: #2A3044; border-color: {BORDER_HI}; }}
QPushButton:pressed {{ background: #1B2030; }}
QPushButton:disabled {{ color: {SUBTLE}; background: {PANEL2}; border-color: #1E2332; }}
QPushButton#primary {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {ACCENT}, stop:1 #6344F5);
    border: 1px solid #8E74FF; color: white; font-weight: 600;
}}
QPushButton#primary:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {ACCENT_HI}, stop:1 {ACCENT});
}}
QPushButton#primary:disabled {{ background: #2F2952; border-color: #3A3461; color: #7C779E; }}
QPushButton#danger {{ color: {BAD}; border-color: rgba(248, 113, 113, 0.3); }}
QPushButton#danger:hover {{ background: rgba(248, 113, 113, 0.15); border-color: {BAD}; }}
QPushButton#flat {{ background: transparent; border: none; padding: 4px 8px; color: {MUTED}; }}
QPushButton#flat:hover {{ background: {RAISED}; color: {TEXT}; }}
QPushButton#chip {{
    background: {PANEL2}; border: 1px solid {BORDER}; border-radius: 13px;
    padding: 4px 11px; font-size: 11px; color: {MUTED};
}}
QPushButton#chip:hover {{ background: {ACCENT_SOFT}; border-color: {ACCENT}; color: {TEXT}; }}
QToolButton#nav_rail {{
    background: transparent; border: none; border-left: 3px solid transparent;
    border-radius: 8px; padding: 8px 4px; color: {MUTED}; font-size: 10px; font-weight: 600;
}}
QToolButton#nav_rail:hover {{ background: {PANEL2}; color: {TEXT}; }}
QToolButton#nav_rail:checked {{
    background: {ACCENT_SOFT}; border-left: 3px solid {ACCENT}; color: #FFFFFF;
}}
QToolButton {{
    background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px 7px;
}}
QToolButton:hover {{ background: {RAISED}; border-color: {BORDER}; }}
QToolButton:checked {{ background: {ACCENT}; color: white; border-color: {ACCENT_HI}; }}
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {BG}; border: 1px solid {BORDER}; border-radius: 7px;
    padding: 5px 8px; selection-background-color: {ACCENT}; color: {TEXT};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox::down-arrow {{ width: 8px; height: 8px; }}
QComboBox QAbstractItemView {{
    background: {PANEL2}; border: 1px solid {BORDER_HI};
    selection-background-color: {ACCENT}; outline: none; padding: 3px;
}}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}
QTextBrowser {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 8px; padding: 8px; }}
QListWidget, QTreeWidget, QTableWidget {{
    background: {BG}; border: 1px solid {BORDER}; border-radius: 8px; outline: none;
    alternate-background-color: {PANEL};
}}
QListWidget::item, QTreeWidget::item {{ padding: 6px 8px; border-radius: 6px; }}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected {{
    background: {ACCENT}; color: white;
}}
QListWidget::item:hover, QTreeWidget::item:hover {{ background: {RAISED}; }}
QHeaderView::section {{
    background: {PANEL2}; border: none; border-bottom: 1px solid {BORDER};
    padding: 6px 8px; color: {MUTED}; font-weight: 600;
}}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{
    background: transparent; color: {MUTED}; padding: 7px 11px;
    border-bottom: 2px solid transparent; font-weight: 600;
}}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px 0; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 0 2px; }}
QScrollBar::handle {{ background: #31374A; border-radius: 4px; min-height: 26px; min-width: 26px; }}
QScrollBar::handle:hover {{ background: #48516E; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
    background: none; border: none; height: 0; width: 0;
}}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: #FFFFFF; border: 2px solid {ACCENT}; width: 11px; height: 11px;
    margin: -5px 0; border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{ background: {ACCENT_HI}; border-color: #FFFFFF; }}
QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator {{
    width: 15px; height: 15px; border-radius: 4px; border: 1px solid {BORDER_HI}; background: {BG};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT}; border: 2px solid #C4B5FD;
}}
QProgressBar {{
    background: {BG}; border: 1px solid {BORDER}; border-radius: 5px;
    height: 8px; text-align: center; color: transparent;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT}, stop:1 {CYAN});
    border-radius: 4px;
}}
QMenu {{
    background: {PANEL2}; border: 1px solid {BORDER_HI}; border-radius: 8px; padding: 5px;
}}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 5px; }}
QMenu::item:selected {{ background: {ACCENT}; color: white; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 5px 6px; }}
QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:hover {{ background: {ACCENT}; }}
QScrollArea {{ border: none; }}
QGroupBox {{
    border: 1px solid {BORDER}; border-radius: 8px; margin-top: 12px;
    padding: 12px 8px 8px 8px; font-weight: 600;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 5px; color: {MUTED}; }}
QStatusBar {{ background: {RAIL}; border-top: 1px solid {BORDER}; color: {MUTED}; font-size: 12px; }}
QDialog {{ background: {PANEL}; }}
"""
