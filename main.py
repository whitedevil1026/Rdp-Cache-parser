"""
RDP Cache Parser - Windows Forensic Tool
==========================================
Just run:   python main.py
The GUI opens and guides you through everything.
"""
import sys
import os

# Add project root to path so imports work regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont
from PySide6.QtCore import Qt
from gui.main_window import MainWindow


def _exception_hook(exc_type, exc_value, exc_tb):
    """Print unhandled exceptions to stderr instead of silently crashing."""
    import traceback
    traceback.print_exception(exc_type, exc_value, exc_tb)


def main():
    # PySide6 handles High-DPI scaling automatically
    sys.excepthook = _exception_hook

    app = QApplication(sys.argv)
    app.setApplicationName("RDP Cache Parser")
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
