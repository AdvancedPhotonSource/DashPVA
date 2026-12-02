#!/usr/bin/env python3
# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: DashPVA
# By: Argonne National Laboratory
#
# BSD OPEN SOURCE LICENSE
#
# Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
#
# ******************************************************************************************************
# DISCLAIMER
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
# ******************************************************************************************************

"""
Base Window Class
A base class for all main window interfaces in the DashPVA application.
Provides common functionality and consistent behavior across all windows.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PyQt5 import uic
from PyQt5.QtCore import QObject, QSettings, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QProgressBar,
    QRadioButton,
    QShortcut,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
)

import dashpva.settings as app_settings
from dashpva.gui.change_review_dialog import ChangeReviewDialog
from dashpva.utils.log_manager import LogManager, get_default_manager

#from dashpva.database import DatabaseInterface
from dashpva.viewer.core.remote_control import attach_remote_control
from dashpva.viewer.documentation.dialog import DocumentationDialog

#di = DatabaseInterface()

project_root = Path(__file__).parent.parent.parent

_SHOW_ALL = object()  # sentinel: visible_actions not passed → show all menus


class _SessionRestoreWorker(QObject):
    preparing = pyqtSignal(int, str)
    prepared = pyqtSignal(int, object)
    failed = pyqtSignal(int, str, str)
    finished = pyqtSignal()

    def __init__(self, entries, prepare):
        super().__init__()
        self.entries = entries
        self.prepare = prepare

    @pyqtSlot()
    def run(self):
        for index, (kind, path) in enumerate(self.entries):
            self.preparing.emit(index, path)
            try:
                prepared = self.prepare(kind, path)
            except Exception as exc:
                self.failed.emit(index, path, str(exc))
                continue
            self.prepared.emit(index, prepared)
        self.finished.emit()


class BaseWindow(QMainWindow):
    """
    Base class for all main windows in the DashPVA application.
    Provides common functionality like file operations, UI loading, and standard menu actions.
    """

    # Signals
    file_opened = pyqtSignal(str)  # Emitted when a file is opened
    file_saved = pyqtSignal(str)   # Emitted when a file is saved

    #: Persist geometry and dock layout to QSettings. Geometry and dock layout
    #: are physical machine state, so they live in Qt's per-user store rather
    #: than a portable TOML/JSON config. False opts out (the area-detector
    #: viewer keeps its own older area_det_* keys).
    persist_state = True

    #: Dock-state version for this viewer. Raise it on the one viewer whose dock
    #: set changed -- Qt drops a saved state whose version does not match, and a
    #: number shared across viewers would retire every other layout as well.
    dock_state_version: int = app_settings.DOCK_STATE_VERSION

    #: objectNames never persisted as inputs (per class; extend in subclasses).
    persist_input_skip: set = set()

    #: Widget type -> (getter, setter) for named-input persistence. Splitters are
    #: included, so splitter positions persist alongside the plain inputs.
    _INPUT_ACCESSORS = (
        (QLineEdit, lambda w: w.text(), lambda w, v: w.setText(str(v))),
        (QComboBox, lambda w: w.currentText(), None),          # setter needs a lookup
        (QDoubleSpinBox, lambda w: w.value(), lambda w, v: w.setValue(float(v))),
        (QSpinBox, lambda w: w.value(), lambda w, v: w.setValue(int(v))),
        (QCheckBox, lambda w: w.isChecked(), lambda w, v: w.setChecked(bool(v))),
        (QRadioButton, lambda w: w.isChecked(), lambda w, v: w.setChecked(bool(v))),
        (QSlider, lambda w: w.value(), lambda w, v: w.setValue(int(v))),
        (QTabWidget, lambda w: w.currentIndex(), lambda w, v: w.setCurrentIndex(int(v))),
        (QSplitter, lambda w: w.sizes(), lambda w, v: w.setSizes([int(x) for x in v])),
    )

    def __init__(self, ui_file_name=None, viewer_name=None, log_manager: LogManager = None,
                 visible_actions=_SHOW_ALL, size_policy: dict = None):
        """
        Initialize the base window.

        Args:
            ui_file_name (str): Name of the UI file to load (without path)
            viewer_name (str, optional): Human-friendly name of the viewer for status messages
            log_manager (LogManager, optional): Injected LogManager to use for logging
            visible_actions (list[str] | None): Top-level menu titles to show, e.g.
                ['File', 'Windows', 'Documentation']. Not passing shows all menus;
                passing None hides all menus.
            size_policy (dict, optional): Window size constraints, e.g.
                {'min_height': 400, 'max_height': 800, 'min_width': 600, 'max_width': 1200}
        """
        super().__init__()
        self.ui_file_name = ui_file_name
        self._visible_actions = visible_actions
        self.current_file_path = None
        self.viewer_name = viewer_name
        # Obtain the logging manager and a per-viewer logger
        try:
            self._log_manager = log_manager or get_default_manager()
        except Exception:
            self._log_manager = None
        try:
            logger_name = self.viewer_name or f"{self.__module__}.{self.__class__.__name__}"
            if self._log_manager is not None:
                self.logger = self._log_manager.get_logger(logger_name)
            else:
                import logging as _logging
                self.logger = _logging.getLogger(logger_name)
        except Exception:
            import logging as _logging
            self.logger = _logging.getLogger(f"{self.__module__}.{self.__class__.__name__}")

        if ui_file_name:
            self.load_ui()

        self.setup_base_connections()
        self._save_shortcut = QShortcut(QKeySequence.Save, self)
        self._save_shortcut.setContext(Qt.WindowShortcut)
        self._save_shortcut.activated.connect(self.handle_save_shortcut)

        if visible_actions is not _SHOW_ALL:
            self._apply_visible_actions()

        if size_policy:
            self._apply_size_policy(size_policy)

        # CPU, GPU, runtime in status bar
        self.init_perf_statusbar()
        self._build_status_progress()

        if self.persist_state:
            QTimer.singleShot(0, self._restore_on_start)
        QTimer.singleShot(0, self._start_remote_control)

    def load_ui(self):
        """Load the UI file for this window."""
        if not self.ui_file_name:
            return

        ui_file = project_root / "gui" / self.ui_file_name
        if ui_file.exists():
            uic.loadUi(str(ui_file), self)
        else:
            QMessageBox.critical(self, "Error", f"UI file not found: {ui_file}")
            sys.exit(1)

    def setup_base_connections(self):
        """Set up connections for standard menu actions."""
        # Only connect if the actions exist (they should from base_mainwindow.ui)
        if hasattr(self, 'actionOpen'):
            self.actionOpen.triggered.connect(self.open_file)
        if hasattr(self, 'actionOpenFolder'):
            self.actionOpenFolder.triggered.connect(self.open_folder)
        if hasattr(self, 'actionSave'):
            self.actionSave.setShortcut(QKeySequence())
            self.actionSave.triggered.connect(self.handle_save_shortcut)
        if hasattr(self, 'actionExit'):
            self.actionExit.triggered.connect(self.close)
        # Documentation menu — wire existing UI action and always ensure the menu exists
        if hasattr(self, 'actionOpenDocumentation'):
            self.actionOpenDocumentation.triggered.connect(self.open_documentation)
        try:
            self.ensure_documentation_menu()
        except Exception:
            pass

        # Ensure a 'Windows' menu exists globally for docks to use
        try:
            self.ensure_windows_menu()
        except Exception:
            pass

    def ensure_documentation_menu(self):
        """Create a 'Documentation' menu on the menu bar if one doesn't already exist."""
        try:
            from PyQt5.QtWidgets import QMenu
            mbar = QMainWindow.menuBar(self)
            for act in mbar.actions():
                m = act.menu()
                if m is not None and m.title() == "Documentation":
                    return m
            doc_menu = QMenu("Documentation", self)
            open_action = QAction("Open", self)
            open_action.triggered.connect(self.open_documentation)
            doc_menu.addAction(open_action)
            mbar.addMenu(doc_menu)
            return doc_menu
        except Exception:
            return None

    def _apply_size_policy(self, size_policy: dict):
        from PyQt5.QtWidgets import QApplication
        screen = QApplication.primaryScreen().size()
        screen_w, screen_h = screen.width(), screen.height()
        if 'min_height' in size_policy:
            self.setMinimumHeight(size_policy['min_height'])
        self.setMaximumHeight(size_policy.get('max_height', screen_h))
        if 'min_width' in size_policy:
            self.setMinimumWidth(size_policy['min_width'])
        self.setMaximumWidth(size_policy.get('max_width', screen_w))

    def _apply_visible_actions(self):
        """Hide top-level menus whose title is not in self._visible_actions (case-insensitive)."""
        allowed = {a.lower() for a in (self._visible_actions or [])}
        try:
            mbar = QMainWindow.menuBar(self)
            for action in mbar.actions():
                menu = action.menu()
                if menu is not None:
                    action.setVisible(menu.title().lower() in allowed)
        except Exception:
            pass

    def ensure_windows_menu(self):
        """Create the 'Windows' menu on the menu bar if it doesn't already exist, and return it."""
        # Acquire a QMenuBar without calling self.menuBar() directly to avoid shadowing issues
        mbar = None
        try:
            mb_attr = getattr(self, 'menuBar', None)
            # If UI provided a QMenuBar attribute, use it
            if isinstance(mb_attr, QMenuBar):
                mbar = mb_attr
            else:
                # Fallback to class-qualified method to avoid any overrides or shadowing
                mbar = QMainWindow.menuBar(self)
        except Exception:
            mbar = None

        # Strict type check before proceeding
        if not isinstance(mbar, QMenuBar):
            return None

        # Try to find an existing 'Windows' menu
        windows_menu = None
        try:
            for act in mbar.actions():
                m = act.menu()
                if m is not None and m.title() == "Windows":
                    windows_menu = m
                    break
        except Exception:
            windows_menu = None

        # Create if missing, then store and return
        if windows_menu is None:
            try:
                from PyQt5.QtWidgets import QMenu
                windows_menu = QMenu("Windows", self)
                mbar.addMenu(windows_menu)
            except Exception:
                windows_menu = None

        self.windows_menu = windows_menu
        return windows_menu

    def get_windows_menu(self):
        """Return the Windows menu, creating it if necessary."""
        return self.ensure_windows_menu()

    def ensure_windows_submenu(self, segment_key=None):
        """Ensure and return a submenu under 'Windows' titled by normalized segment_key.
        Normalization: (segment_key or "").strip().lower(); empty -> 'other'.
        Keeps the 'other' submenu as the bottom-most entry within the Windows menu.
        """
        windows_menu = self.ensure_windows_menu()
        if windows_menu is None:
            return None
        key = (segment_key or "").strip().lower()
        if not key:
            key = "other"
        if not hasattr(self, '_windows_submenus'):
            self._windows_submenus = {}
        submenu = self._windows_submenus.get(key)
        if submenu is None:
            from PyQt5.QtWidgets import QMenu
            submenu = QMenu(key, self)
            windows_menu.addMenu(submenu)
            self._windows_submenus[key] = submenu
            # Keep 'other' at bottom by moving its action to end if it exists
            other = self._windows_submenus.get('other')
            if other is not None:
                for act in list(windows_menu.actions()):
                    if act.menu() is other:
                        windows_menu.removeAction(act)
                        windows_menu.addMenu(other)
                        break
        return submenu


    def add_dock_toggle_action(self, dock, title: str, segment_name=None):
        """Add a checkable action for the given dock under a segmented Windows submenu and wire visibility sync.
        Segment normalization: (segment_name or "").strip().lower(); empty -> "other".
        """
        windows_menu = self.ensure_windows_menu()
        if windows_menu is None:
            return None
        submenu = self.ensure_windows_submenu(segment_name)
        action = QAction(str(title), self)
        action.setCheckable(True)
        action.setChecked(dock.isVisible())
        action.toggled.connect(lambda checked: dock.setVisible(bool(checked)))
        def _sync_check(visible, act=action):
            act.blockSignals(True)
            act.setChecked(bool(visible))
            act.blockSignals(False)
        dock.visibilityChanged.connect(_sync_check)
        submenu.addAction(action)
        return action

    def add_windows_menu_action(self, action, segment_name=None):
        """Add an arbitrary action to the segmented Windows menu under the specified submenu."""
        submenu = self.ensure_windows_submenu(segment_name)
        if submenu is not None and action is not None:
            submenu.addAction(action)
        return action

    def open_file(self):
        """
        Handle File -> Open action.
        Shows file dialog and calls load_file_content if a file is selected.
        """
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open File",
            "",
            self.get_file_filters()
        )
        if file_path:
            self.current_file_path = file_path
            self.load_file_content(file_path)
            self.file_opened.emit(file_path)

    def save_file(self):
        """
        Handle File -> Save action.
        Shows file dialog and calls save_file_content if a path is selected.
        """
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save File",
            "",
            self.get_file_filters()
        )
        if file_path:
            self.current_file_path = file_path
            self.save_file_content(file_path)
            self.file_saved.emit(file_path)

    def handle_save_shortcut(self) -> None:
        """Handle the window's Save action and Ctrl+S shortcut."""
        self.save_file()

    def get_file_filters(self):
        """
        Get file filters for open/save dialogs.
        Override in subclasses to provide specific file types.

        Returns:
            str: File filter string for QFileDialog
        """
        return "All Files (*)"

    def load_file_content(self, file_path):
        """
        Load content from the specified file.
        Override in subclasses to implement specific loading logic.

        Args:
            file_path (str): Path to the file to load
        """
        # Base implementation - override in subclasses
        self.update_status(f"Loaded: {os.path.basename(file_path)}")

    def open_folder(self):
        """
        Handle File -> Open Folder action.
        Shows folder dialog and calls load_folder_content if a folder is selected.
        Override in subclasses to implement specific folder loading logic.
        """
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "Select Folder",
            ""
        )
        if folder_path:
            self.load_folder_content(folder_path)

    def load_folder_content(self, folder_path):
        """
        Load content from the specified folder.
        Override in subclasses to implement specific folder loading logic.

        Args:
            folder_path (str): Path to the folder to load
        """
        # Base implementation - override in subclasses
        self.update_status(f"Opened folder: {os.path.basename(folder_path)}")

    def save_file_content(self, file_path):
        """
        Save content to the specified file.
        Override in subclasses to implement specific saving logic.

        Args:
            file_path (str): Path to save the file to
        """
        # Base implementation - override in subclasses
        self.update_status(f"Saved: {os.path.basename(file_path)}")

    def open_documentation(self):
        """Open the documentation dialog without disabling the main window (modeless)."""
        try:
            # Keep a reference so it isn't garbage collected
            self._documentation_dialog = DocumentationDialog(self)
            dlg = self._documentation_dialog
            # Delete dialog on close to avoid leaks
            try:
                dlg.setAttribute(Qt.WA_DeleteOnClose, True)
            except Exception:
                pass
            # Auto-discovery is handled by the dialog; pass this viewer instance
            dlg.open_for_viewer(self)
            dlg.setWindowTitle("Documentation")
            dlg.resize(900, 700)
            # Show modeless, do not block/disable main window
            dlg.show()
        except Exception as e:
            self.update_status(f"Failed to open documentation: {e}", level='error')

    def update_status(self, message, level: str = 'info', source: str = None):
        """
        Update the status label with a message and include the viewer name.
        Also emits the message to the application logger with the logger name set to the viewer name.

        Args:
            message (str): Status message to display
            level (str): Optional level ('debug', 'info', 'warning', 'error')
            source (str): Optional override for viewer/source name; defaults to self.viewer_name
        """
        # Compose prefixed message for UI only; logging uses logger name
        src = source or getattr(self, 'viewer_name', None) or self.__class__.__name__
        prefix = f"[{src}] "
        full_msg = f"{prefix}{message}" if isinstance(message, str) else message

        # Update status label if it exists
        if hasattr(self, 'label_status'):
            try:
                self.label_status.setText(full_msg)
            except Exception:
                # Fallback to plain message if label does not accept complex types
                self.label_status.setText(str(message))

        # Log via LogManager at the requested level. If source override differs from logger name,
        # include the source prefix to disambiguate in the log message.
        try:
            log_text = str(message)
            if source and source != getattr(self, 'viewer_name', None):
                log_text = f"{prefix}{message}"
            lvl = (level or 'info').lower()
            if hasattr(self, 'logger'):
                if lvl == 'debug':
                    self.logger.debug(log_text)
                elif lvl == 'warning':
                    self.logger.warning(log_text)
                elif lvl == 'error':
                    # Include traceback automatically if an exception is active
                    include_exc = False
                    try:
                        etype, evalue, etb = sys.exc_info()
                        include_exc = etype is not None
                    except Exception:
                        include_exc = False
                    if include_exc:
                        self.logger.error(log_text, exc_info=True)
                    else:
                        self.logger.error(log_text)
                else:
                    self.logger.info(log_text)
        except Exception:
            pass

    def init_perf_statusbar(self):
        sb = QMainWindow.statusBar(self)
        self._cpu_label = QLabel("CPU: -%")
        self._gpu_label = QLabel("GPU: N/A")
        self._runtime_label = QLabel("Runtime: 0s")
        self._mem_label = QLabel("RAM: -")
        self._mem_label.setObjectName("perfMemory")
        self._mem_label.setToolTip(
            "Memory used by this window's process, and its share of the machine's RAM. "
            "Orange/red means frame caches are large — lower the cache size or clear caches."
        )
        sb.addPermanentWidget(self._mem_label)
        sb.addPermanentWidget(self._cpu_label)
        sb.addPermanentWidget(self._gpu_label)
        sb.addPermanentWidget(self._runtime_label)
        self._start_time = time.monotonic()
        self._cpu_prev = None
        self._perf_timer = QTimer(self)
        self._perf_timer.setInterval(1000)
        self._perf_timer.timeout.connect(self._update_perf_labels)
        self._perf_timer.start()

    def _build_status_progress(self) -> None:
        """Add the shared, normally hidden activity indicator to the status bar."""
        self._status_progress = QProgressBar(self)
        self._status_progress.setObjectName("statusProgress")
        self._status_progress.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Maximum)
        self._status_progress.setTextVisible(False)
        self._status_progress_label = QLabel("", self)
        self._status_progress_label.setObjectName("statusProgressLabel")
        self.statusBar().addWidget(self._status_progress)
        self.statusBar().addWidget(self._status_progress_label)
        self.hide_status_progress()

    def show_status_progress(self, message: str, maximum: int = 0, value: int = 0) -> None:
        """Show shared status-bar progress; maximum zero selects busy mode."""
        self._status_progress.setRange(0, max(0, maximum))
        if maximum > 0:
            self._status_progress.setValue(value)
        self._status_progress_label.setText(message)
        self._status_progress.show()
        self._status_progress_label.show()

    def update_status_progress(self, message: str, value: int) -> None:
        """Update the shared status-bar activity text and determinate value."""
        self._status_progress_label.setText(message)
        self._status_progress.setValue(value)
        QApplication.processEvents()

    def hide_status_progress(self) -> None:
        """Hide and clear the shared status-bar activity indicator."""
        self._status_progress.hide()
        self._status_progress_label.hide()
        self._status_progress_label.clear()

    def _update_perf_labels(self):
        # CPU — /proc/stat is Linux-only; use psutil or skip on other platforms
        try:
            with open("/proc/stat", "r") as f:
                parts = f.readline().split()
            vals = list(map(int, parts[1:]))
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals[:8]) if len(vals) >= 8 else sum(vals)
            if self._cpu_prev is not None:
                ptotal, pidle = self._cpu_prev
                dt = total - ptotal
                didle = idle - pidle
                if dt > 0:
                    percent = (dt - didle) * 100.0 / dt
                    self._cpu_label.setText(f"CPU: {percent:.0f}%")
            self._cpu_prev = (total, idle)
        except OSError:
            self._cpu_label.setText("CPU: N/A")

        # GPU
        gpu_text = "GPU: N/A"
        smi = shutil.which("nvidia-smi")
        if smi is not None:
            res = subprocess.run([smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            lines = res.stdout.strip().splitlines()
            if lines:
                val = lines[0].strip()
                if val.isdigit():
                    gpu_text = f"GPU: {int(val)}%"
        self._gpu_label.setText(gpu_text)

        self._update_memory_label()

        # Runtime
        elapsed = int(time.monotonic() - self._start_time)
        self._runtime_label.setText(f"Runtime: {elapsed}s")

    def _update_memory_label(self):
        """Resident memory of this process from /proc (Linux); hidden elsewhere."""
        try:
            rss_kb = total_kb = None
            with open("/proc/self/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_kb = int(line.split()[1])
                        break
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        total_kb = int(line.split()[1])
                        break
        except (OSError, ValueError):
            self._mem_label.hide()
            return
        if not rss_kb or not total_kb:
            self._mem_label.hide()
            return
        fraction = rss_kb / total_kb
        level = (
            "error" if fraction >= app_settings.MEMORY_ERROR_FRACTION
            else "warning" if fraction >= app_settings.MEMORY_WARN_FRACTION
            else "normal"
        )
        self._mem_label.setText(f"RAM: {rss_kb / 1048576:.1f} GB ({fraction:.0%})")
        if self._mem_label.property("memoryLevel") != level:
            self._mem_label.setProperty("memoryLevel", level)
            self._mem_label.style().unpolish(self._mem_label)
            self._mem_label.style().polish(self._mem_label)

    def setup_window_properties(self, title, width=800, height=600):
        """
        Set up basic window properties.

        Args:
            title (str): Window title
            width (int): Window width
            height (int): Window height
        """
        self.setWindowTitle(title)
        # If no explicit viewer_name was set, derive a friendly name from the title
        if not getattr(self, 'viewer_name', None) and isinstance(title, str):
            # Use the segment before the first ' - ' as the viewer name
            self.viewer_name = title.split(' - ')[0].strip() or self.__class__.__name__
        self.resize(width, height)

    #: Set once a close has been approved, so a subclass closeEvent that ends in
    #: super().closeEvent(event) does not prompt a second time.
    _close_confirmed = False

    #: Enable/disable the unsaved-changes gate for this window. None follows
    #: app_settings.CONFIRM_UNSAVED_CHANGES_ON_CLOSE; True or False overrides it
    #: on the class or on a single instance, and takes effect immediately.
    confirm_unsaved_changes = None

    def has_unsaved_changes(self) -> bool:
        """Whether this window holds edits that are not yet persisted.

        The default never reports dirty, so windows that cannot be edited go on
        closing straight away. Override together with :meth:`save_changes`.
        """
        return False

    def save_changes(self) -> bool:
        """Persist pending edits; return True only if the save fully succeeded.

        Every failure path -- validation, a revision conflict, a declined
        confirmation, a failed restart -- must return False rather than raise,
        because :meth:`confirm_close` keeps the window open on False so edits
        are never lost to a save that did not land.
        """
        return True


    def unsaved_changes_text(self) -> str:
        """Body text for the prompt shown when closing with unsaved changes."""
        return "This window has unsaved changes."

    def unsaved_changes_rows(self) -> list:
        """Pending changes as ``(kind, key, old, new)``, kind ``change``/``add``/``remove``.

        Drives the Show Details review table. Returning an empty list omits the
        button, so a window can adopt :meth:`confirm_close` without one.
        """
        return []

    def is_change_editable(self, key: str) -> bool:
        """Whether a reviewed change's new value can be edited or dropped.

        Override to return False for keys :meth:`apply_change_decisions` cannot
        write back, so the table shows them read-only rather than silently
        discarding an edit.
        """
        return True

    def apply_change_decisions(self, kept: list, dropped: list) -> None:
        """Write reviewed changes back into this window's widgets.

        *kept* carries any value the operator edited in the table; *dropped*
        must be reverted to its old value. Both are ``(kind, key, old, new)``.
        """

    def review_changes(self, rows: list) -> None:
        """Show the editable review table for *rows* and apply the decisions."""
        result = ChangeReviewDialog.review(self, rows, is_editable=self.is_change_editable)
        if result is not None:
            self.apply_change_decisions(*result)

    def confirm_close(self, event) -> bool:
        """Save / Discard / Cancel gate for closing a dirty editor.

        Call at the top of a subclass ``closeEvent``, before any teardown, and
        return immediately when the result is False -- the event has already
        been ignored and the window stays open.

        Example:
            def closeEvent(self, event):
                if not self.confirm_close(event):
                    return
                self.worker.stop()
                event.accept()
        """
        enabled = (
            app_settings.CONFIRM_UNSAVED_CHANGES_ON_CLOSE
            if self.confirm_unsaved_changes is None
            else self.confirm_unsaved_changes
        )
        while enabled and not self._close_confirmed:
            if not self.has_unsaved_changes():
                break
            rows = self.unsaved_changes_rows()
            box = QMessageBox(self)
            box.setWindowTitle("Unsaved Changes")
            text = self.unsaved_changes_text()
            if rows:
                text = f"{text}\n\n{len(rows)} pending change(s)."
            box.setText(text)
            box.setStandardButtons(QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            box.setDefaultButton(QMessageBox.Save)
            details = box.addButton("Show Details...", QMessageBox.ActionRole) if rows else None
            box.exec_()
            clicked = box.clickedButton()
            if details is not None and clicked is details:
                # Reviewing can drop every change, which leaves the editor clean.
                self.review_changes(rows)
                continue
            answer = box.standardButton(clicked)
            if answer == QMessageBox.Discard or (
                answer == QMessageBox.Save and self.save_changes()
            ):
                break
            event.ignore()
            return False
        self._close_confirmed = True
        return True

    # ---- Machine-local UI persistence (QSettings, per viewer type) ----

    def _qsettings(self) -> QSettings:
        """QSettings scoped to this window's type (org "DashPVA")."""
        return QSettings("DashPVA", type(self).__name__)

    def _persisted_inputs(self):
        """Yield ``(name, widget, getter, setter)`` for every persistable input.

        Anything without a stable objectName is skipped: Qt's internal children
        are named ``qt_*``, and unnamed designer widgets have no key to store
        them under. ``seen`` guards against a widget matching twice.
        """
        seen = set()
        for cls, getter, setter in self._INPUT_ACCESSORS:
            for w in self.findChildren(cls):
                name = w.objectName()
                if (not name or name.startswith('qt_') or name in seen
                        or name in self.persist_input_skip):
                    continue
                seen.add(name)
                yield name, w, getter, setter

    def session_inputs(self) -> dict:
        """Current value of every named input, keyed by objectName."""
        values = {}
        for name, w, getter, _ in self._persisted_inputs():
            try:
                values[name] = getter(w)
            except Exception:
                pass
        return values

    def apply_session_inputs(self, values: dict) -> None:
        """Re-apply saved input values, skipping anything that no longer fits."""
        for name, w, _, setter in self._persisted_inputs():
            if name not in values:
                continue
            value = values[name]
            try:
                if isinstance(w, QComboBox):
                    # Items may be populated at runtime; only restore a choice
                    # that actually exists, never inject a new one.
                    idx = w.findText(str(value))
                    if idx >= 0:
                        w.setCurrentIndex(idx)
                    elif w.isEditable():
                        w.setEditText(str(value))
                elif setter is not None:
                    setter(w, value)
            except Exception:
                pass

    def save_inputs(self) -> None:
        """Write the named inputs' values to this window's store."""
        if not self.persist_state:
            return
        self._qsettings().setValue("inputs", json.dumps(self.session_inputs()))

    def restore_inputs(self) -> None:
        """Re-apply the input values saved by the previous session."""
        if not self.persist_state:
            return
        raw = self._qsettings().value("inputs")
        if not raw:
            return
        try:
            values = json.loads(raw)
        except (TypeError, ValueError):
            return
        if isinstance(values, dict) and values:
            self.apply_session_inputs(values)

    def session_paths(self) -> list:
        """Open files/folders as ``[[kind, path], ...]``, kind "file"/"folder"."""
        return []

    def session_view(self) -> dict:
        """What the window was showing (e.g. file, dataset, tab, frame); {} for nothing."""
        return {}

    def restore_session_view(self, view: dict) -> None:
        """Show again what :meth:`session_view` saved, once the session's files are open."""

    def load_session_folder_content(self, folder_path: str) -> None:
        """Load a saved folder; viewers may override for per-file restore safeguards."""
        self.load_folder_content(folder_path)

    def prepare_session_entry(self, kind: str, path: str):
        """Prepare a saved entry in the restore worker without touching Qt widgets."""
        return kind, path

    def apply_session_entry(self, prepared) -> None:
        """Apply one worker result on the GUI thread."""
        kind, path = prepared
        if kind == "folder":
            self.load_session_folder_content(path)
        else:
            self.load_file_content(path)

    def restore_session_path_order(self, entries: list) -> None:
        """Restore viewer-specific ordering after all saved paths have loaded."""

    def should_restore_session_file(self, file_path: str) -> bool:
        """Return whether a file is small enough to reopen automatically."""
        return os.path.getsize(file_path) < app_settings.SESSION_RESTORE_MAX_BYTES

    def restore_session(self) -> None:
        """Reopen the files and folders that were open when this window closed.

        Entries that no longer exist are dropped, and files at or above
        ``app_settings.SESSION_RESTORE_MAX_BYTES`` are skipped so a huge dataset
        cannot stall startup. Preparation runs in a worker thread while Qt widget
        updates remain on the GUI thread.
        """
        if not self.persist_state:
            return
        thread = getattr(self, "_session_restore_thread", None)
        if thread is not None and thread.isRunning():
            return
        raw = self._qsettings().value("session")
        if not raw:
            return
        try:
            entries = json.loads(raw)
        except (TypeError, ValueError):
            return

        pending, skipped = [], []
        for entry in entries or []:
            if not (isinstance(entry, (list, tuple)) and len(entry) == 2):
                continue
            kind, path = entry
            if not isinstance(path, str):
                continue
            if kind == "file" and not os.path.isfile(path):
                continue
            if kind == "folder" and not os.path.isdir(path):
                continue
            if kind not in {"file", "folder"}:
                continue
            if kind == "file":
                try:
                    if not self.should_restore_session_file(path):
                        skipped.append(path)
                        continue
                except OSError:
                    continue
            pending.append((kind, path))

        if skipped:
            self.update_status(
                f"Skipped {len(skipped)} large file(s) from the last session", 'warning')
        if not pending:
            return

        try:
            view = json.loads(self._qsettings().value("session_view") or "{}")
        except (TypeError, ValueError):
            view = {}

        self._session_restore_entries = pending
        self._session_restore_view = view if isinstance(view, dict) else {}
        self._session_restore_applied = 0
        self.show_status_progress("Restoring previous session...", len(pending))
        self._session_restore_thread = QThread(self)
        self._session_restore_worker = _SessionRestoreWorker(
            pending, self.prepare_session_entry)
        self._session_restore_worker.moveToThread(self._session_restore_thread)
        self._session_restore_thread.started.connect(self._session_restore_worker.run)
        self._session_restore_worker.preparing.connect(self._on_session_restore_preparing)
        self._session_restore_worker.prepared.connect(self._on_session_restore_prepared)
        self._session_restore_worker.failed.connect(self._on_session_restore_failed)
        self._session_restore_worker.finished.connect(self._finish_session_restore)
        self._session_restore_worker.finished.connect(self._session_restore_thread.quit)
        self._session_restore_thread.finished.connect(self._session_restore_worker.deleteLater)
        self._session_restore_thread.finished.connect(self._clear_session_restore_worker)
        self._session_restore_thread.finished.connect(self._session_restore_thread.deleteLater)
        self._session_restore_thread.start()

    @pyqtSlot()
    def _clear_session_restore_worker(self) -> None:
        self._session_restore_worker = None
        self._session_restore_thread = None

    @pyqtSlot(int, str)
    def _on_session_restore_preparing(self, index: int, path: str) -> None:
        self.update_status_progress(f"Opening {os.path.basename(path)}...", index)

    @pyqtSlot(int, object)
    def _on_session_restore_prepared(self, _index: int, prepared) -> None:
        try:
            self.apply_session_entry(prepared)
        except Exception as exc:
            self.update_status(f"Could not restore session item: {exc}", 'warning')
        self._session_restore_applied += 1
        self._status_progress.setValue(self._session_restore_applied)

    @pyqtSlot(int, str, str)
    def _on_session_restore_failed(self, _index: int, path: str, error: str) -> None:
        self.update_status(
            f"Could not reopen {os.path.basename(path)}: {error}", 'warning')

    @pyqtSlot()
    def _finish_session_restore(self) -> None:
        entries = self._session_restore_entries
        view = self._session_restore_view
        self._status_progress.setValue(len(entries))
        self.hide_status_progress()
        self.restore_session_path_order(entries)
        if view:
            self.restore_session_view(view)

    def save_layout(self) -> None:
        """Persist geometry, dock layout, inputs, the open files and the current view."""
        if not self.persist_state:
            return
        s = self._qsettings()
        s.setValue("geometry", self.saveGeometry())
        s.setValue("dock_state", self.saveState(self.dock_state_version))
        self.save_inputs()
        s.setValue("session", json.dumps(self.session_paths()))
        s.setValue("session_view", json.dumps(self.session_view()))

    def restore_geometry(self) -> None:
        """Restore window geometry, clamped to the current screen.

        Safe to call from ``__init__``. Geometry saved on a larger monitor
        would otherwise reopen off the edge of a smaller one.
        """
        if not self.persist_state:
            return
        geom = self._qsettings().value("geometry")
        if not geom:
            return
        try:
            self.restoreGeometry(geom)
            avail = self.screen().availableGeometry()
            if self.width() > avail.width() or self.height() > avail.height():
                self.resize(min(self.width(), avail.width()),
                            min(self.height(), avail.height()))
        except Exception:
            pass

    def restore_dock_state(self) -> None:
        """Restore dock layout. Call only once this window's docks exist.

        Qt drops a saved state whose version does not match, so bumping this
        viewer's ``dock_state_version`` retires its stale layouts instead of
        restoring docks into places that no longer exist.
        """
        if not self.persist_state:
            return
        state = self._qsettings().value("dock_state")
        if state:
            try:
                self.restoreState(state, self.dock_state_version)
            except Exception:
                pass

    def _restore_on_start(self) -> None:
        """Restore once __init__ has finished, on the next event-loop turn.

        Deferred so every subclass __init__ body is done: its docks exist (dock
        state cannot be restored before them) and its hardcoded defaults are
        already set, which would otherwise overwrite restored values. Doing it
        here rather than in each subclass also means no window can forget to.
        """
        if not self.persist_state:
            return
        self.restore_layout()
        self.restore_inputs()
        # after the window has painted, so loading files never leaves it black
        QTimer.singleShot(app_settings.SESSION_RESTORE_DELAY_MS, self.restore_session)

    def restore_layout(self) -> None:
        """Geometry and docks together, for windows whose docks already exist."""
        self.restore_geometry()
        self.restore_dock_state()

    def closeEvent(self, event):
        """Close only once any unsaved edits have been saved or discarded.

        Override in subclasses to add teardown, calling :meth:`confirm_close`
        first so the gate runs before anything is torn down.
        """
        if not self.confirm_close(event):
            return
        thread = getattr(self, "_session_restore_thread", None)
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait()
        if getattr(self, "_remote_control", None) is not None:
            self._remote_control.stop()
        self.save_layout()
        event.accept()

    def remote_commands(self) -> dict:
        """Commands the MCP server may run on this window, as ``{name: callable}``; empty disables it."""
        return {}

    def _start_remote_control(self) -> None:
        commands = self.remote_commands()
        if not commands:
            return
        self._remote_control = attach_remote_control(self, commands)
        if self._remote_control is None:
            self.logger.warning("Remote control socket unavailable")

    def save_checkable_state(self, settings, widget, key: str) -> None:
        """Persist a checkable widget's checked state (e.g. a collapsible section)."""
        settings.setValue(key, widget.isChecked())

    def restore_checkable_state(self, settings, widget, key: str, default: bool = False) -> None:
        """Restore a checked state previously saved with :meth:`save_checkable_state`."""
        widget.setChecked(settings.value(key, default, type=bool))

    def set_viewer_name(self, name: str) -> None:
        """Set or update the viewer name used in status messages."""
        try:
            self.viewer_name = str(name) if name else None
        except Exception:
            self.viewer_name = None
        # Rebind logger to use the updated viewer_name for subsequent logs
        try:
            if hasattr(self, '_log_manager') and self._log_manager is not None:
                new_name = self.viewer_name or f"{self.__module__}.{self.__class__.__name__}"
                self.logger = self._log_manager.get_logger(new_name)
        except Exception:
            pass
