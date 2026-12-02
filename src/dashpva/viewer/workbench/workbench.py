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
Workbench Window
A PyQt-based application for analyzing HDF5 data with 2D visualization capabilities.
Inherits from BaseWindow for consistent functionality across the application.
"""

import glob
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QObject, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QSlider,
    QTableWidgetItem,
    QTreeWidgetItem,
    QTreeWidgetItemIterator,
    QVBoxLayout,
    QWidget,
)

import dashpva.settings as app_settings
from dashpva.gui import configure_app
from dashpva.utils.hdf5_loader import HDF5Loader
from dashpva.utils.log_manager import get_default_manager

# Dimension-specific controls
from dashpva.viewer.controls.controls_1d import Controls1D
from dashpva.viewer.core.base_window import BaseWindow

# Docks
from dashpva.viewer.workbench.dock_window import DockWindow
from dashpva.viewer.workbench.docks.data_structure import DataStructureDock

#from dashpva.viewer.workbench.docks.dash_ai import DashAI
from dashpva.viewer.workbench.docks.dock_win import DockWinDock
from dashpva.viewer.workbench.docks.info_2d_dock import Info2DDock
from dashpva.viewer.workbench.docks.info_3d_dock import Info3DDock
from dashpva.viewer.workbench.docks.roi_calc import ROICalcDock
from dashpva.viewer.workbench.docks.slice_plane import SlicePlaneDock
from dashpva.viewer.workbench.managers.roi_manager import ROIManager
from dashpva.viewer.workbench.remote_commands import workbench_commands
from dashpva.viewer.workbench.workspace.workspace_2d import Workspace2D
from dashpva.viewer.workbench.workspace.workspace_3d import Workspace3D


class WorkbenchWindow(BaseWindow):
    """
    Workbench window for data analysis.
    Inherits from BaseWindow and adds specific functionality for HDF5 analysis.
    """

    # === Initialization & UI Setup ===
    _ALWAYS_LOAD_ALL_KEY = "session_restore/always_load_all"

    def __init__(self):
        """Initialize the Workbench window."""
        super().__init__(ui_file_name="workbench/workbench.ui", viewer_name="Workbench")
        self.setup_window_properties("Workbench - Data Analysis", 1600, 1000)
        self._setup_session_restore_settings()

        # ====== DOCKS START ====== #
        # 2d
        #self.dash_sam_dock = DashAI(main_window=self)

        # 3d

        # other
        self.data_structure_dock = DataStructureDock(main_window=self, segment_name="other", dock_area=Qt.LeftDockWidgetArea)
        # info dock (2D)
        self.info_2d_dock = Info2DDock(main_window=self, title="2D Info", segment_name="2d", dock_area=Qt.RightDockWidgetArea)
        # info dock (3D)
        self.info_3d_dock = Info3DDock(main_window=self, title="3D Info", segment_name="3d", dock_area=Qt.RightDockWidgetArea, show=False)
        # Add Window control dock — hidden by default
        try:
            self.add_window_dock = DockWinDock(main_window=self, segment_name="other", dock_area=Qt.RightDockWidgetArea, show=False)
        except Exception:
            self.add_window_dock = None
        # roi
        self.roi_calc_dock = ROICalcDock(main_window=self, segment_name="other", dock_area=Qt.RightDockWidgetArea)

        # Alias Workbench's tree to the dock's tree widget
        self.tree_data = self.data_structure_dock.tree_data
        self.tree_data.itemExpanded.connect(self._populate_prepared_hdf5_item)
        # Hide any fixed left panel from the UI and give space to analysis
        if hasattr(self, 'leftPanel') and self.leftPanel is not None:
            self.leftPanel.hide()
        if hasattr(self, 'mainSplitter') and self.mainSplitter is not None:
            self.mainSplitter.setSizes([0, self.width()])
        # ======= DOCKS END ======== #


        # ======= TABS START ======= #
        self.tab_1d = None
        self.tab_2d = None
        self.tab_3d = Workspace3D(parent=self, main_window=self)
        # Slice Controls dock (left, under Data Structure)
        try:
            self.slice_plane_dock = SlicePlaneDock(main_window=self, segment_name="3d", dock_area=Qt.LeftDockWidgetArea, show=False)
            # Position below Data Structure dock
            try:
                self.splitDockWidget(self.data_structure_dock, self.slice_plane_dock, Qt.Vertical)
            except Exception:
                pass
        except Exception:
            pass
        # ======= TABS END ========= #


        # ===== CONTROLS START ===== #
        self.controls_1d = Controls1D(self)
        # 2D controls are wired inside Workspace2D (see workspace/workspace_2d.py)
        # ======== CONTROLS END ======= #

        # ROI manager to centralize ROI logic
        self.roi_manager = ROIManager(self)
        # Minimal wiring for ROICalcDock when ROIManager is created after the dock:
        # subscribe ROICalcDock to ROIManager events and populate its A/B combos.
        try:
            if hasattr(self, 'roi_calc_dock') and self.roi_calc_dock is not None:
                self.roi_manager.add_listener(self.roi_calc_dock._on_roi_manager_event)
                self.roi_calc_dock._refresh_memory_rois()
        except Exception:
            pass
        # Track secondary dock windows (modeless)
        self._dock_windows = []

        # Create the 2D workspace tab (owns the 2D viewer, controls and playback)
        self.tab_2d = Workspace2D(parent=self, main_window=self)
        try:
            # Keep the 2D tab first in the bar and selected by default
            bar = self.tabWidget_analysis.tabBar()
            bar.moveTab(self.tabWidget_analysis.indexOf(self.tab_2d), 0)
            self.tabWidget_analysis.setCurrentWidget(self.tab_2d)
        except Exception:
            pass
        self.setup_1d_workspace()
        self.setup_workbench_connections()

        # Use shared HDF5 loader utility
        self.h5loader = HDF5Loader()

        # == FILE PATH INFO START ====== #
        self.current_file_path = None
        self.selected_dataset_path = None
        # ==== FILE PATH INFO END ====== #


        # ROI state
        self.rois = []
        self.current_roi = None
        # ROI dock mappings
        self.roi_by_item = {}
        self.item_by_roi_id = {}
        self.roi_names = {}
        self.stats_row_by_roi_id = {}
        self.roi_plot_docks_by_roi_id = {}
        # Setup dock to track ROIs and stats
        try:
            self.roi_manager.setup_docks()
        except Exception:
            pass

    # === 2D workspace forwarding ===
    # The 2D viewer lives in Workspace2D (self.tab_2d). These read-only forwards
    # let ROI managers/docks and legacy callers keep using self.<attr> unchanged.
    @property
    def image_view(self):
        tab = getattr(self, 'tab_2d', None)
        return tab.image_view if tab is not None else None

    @property
    def plot_item(self):
        tab = getattr(self, 'tab_2d', None)
        return tab.plot_item if tab is not None else None

    @property
    def frame_spinbox(self):
        tab = getattr(self, 'tab_2d', None)
        return tab.frame_spinbox if tab is not None else None

    @property
    def current_2d_data(self):
        tab = getattr(self, 'tab_2d', None)
        return tab.current_2d_data if tab is not None else None

    @property
    def axis_2d_x(self):
        tab = getattr(self, 'tab_2d', None)
        return tab.axis_2d_x if tab is not None else None

    @property
    def axis_2d_y(self):
        tab = getattr(self, 'tab_2d', None)
        return tab.axis_2d_y if tab is not None else None

    def display_2d_data(self, data):
        if getattr(self, 'tab_2d', None) is not None:
            return self.tab_2d.display_2d_data(data)

    def clear_2d_plot(self):
        if getattr(self, 'tab_2d', None) is not None:
            return self.tab_2d.clear_2d_plot()

    def get_current_frame_data(self):
        tab = getattr(self, 'tab_2d', None)
        return tab.get_current_frame_data() if tab is not None else None

    def start_playback(self):
        if getattr(self, 'tab_2d', None) is not None:
            return self.tab_2d.start_playback()

    def open_roi_2d_plot_dock(self, roi):
        if getattr(self, 'tab_2d', None) is not None:
            return self.tab_2d.open_roi_2d_plot_dock(roi)

    def _select_2d_tab(self):
        try:
            if getattr(self, 'tab_2d', None) is not None:
                self.tabWidget_analysis.setCurrentWidget(self.tab_2d)
        except Exception:
            pass

    def setup_roi_dock(self):
        try:
            self.roi_dock = QDockWidget("ROIs", self)
            self.roi_dock.setAllowedAreas(Qt.RightDockWidgetArea)
            self.roi_list = QListWidget()
            try:
                self.roi_list.itemClicked.connect(self.on_roi_list_item_clicked)
                self.roi_list.itemDoubleClicked.connect(self.on_roi_list_item_double_clicked)
                # Enable right-click context menu on ROI list
                self.roi_list.setContextMenuPolicy(Qt.CustomContextMenu)
                self.roi_list.customContextMenuRequested.connect(self.show_roi_list_context_menu)
            except Exception:
                pass
            self.roi_dock.setWidget(self.roi_list)
            self.addDockWidget(Qt.RightDockWidgetArea, self.roi_dock)
            try:
                self.roi_dock.visibilityChanged.connect(self.on_rois_dock_visibility_changed)
            except Exception:
                pass
        except Exception as e:
            self.update_status(f"Error setting up ROI dock: {e}")

    def format_roi_text(self, roi):
        try:
            pos = roi.pos()
            size = roi.size()
            x = int(pos.x())
            y = int(pos.y())
            w = int(size.x())
            h = int(size.y())
            name = self.get_roi_name(roi)
            return f"{name}: x={x}, y={y}, w={w}, h={h}"
        except Exception:
            return "ROI"

    def add_roi_to_dock(self, roi):
        try:
            if not hasattr(self, 'roi_list') or self.roi_list is None:
                return
            text = self.format_roi_text(roi)
            item = QListWidgetItem(text)
            self.roi_list.addItem(item)
            self.roi_by_item[item] = roi
            self.item_by_roi_id[id(roi)] = item
        except Exception as e:
            self.update_status(f"Error adding ROI to dock: {e}")

    def update_roi_item(self, roi):
        try:
            item = self.item_by_roi_id.get(id(roi))
            if item is not None:
                item.setText(self.format_roi_text(roi))
        except Exception:
            pass

    def on_roi_list_item_clicked(self, item):
        try:
            roi = self.roi_manager.roi_by_item.get(id(item))
            if roi:
                self.set_active_roi(roi)
        except Exception as e:
            self.update_status(f"Error selecting ROI from dock: {e}")

    def on_roi_list_item_double_clicked(self, item):
        try:
            roi = self.roi_manager.roi_by_item.get(id(item))
            if roi:
                self.show_roi_stats_for_roi(roi)
        except Exception as e:
            self.update_status(f"Error showing ROI stats from dock: {e}")

    def show_roi_list_context_menu(self, position):
        """Show context menu for ROI list items with an option to open a PyQtGraph view of the ROI."""
        try:
            if not hasattr(self, 'roi_list') or self.roi_list is None:
                return
            item = self.roi_list.itemAt(position)
            if item is None:
                return
            roi = self.roi_manager.roi_by_item.get(id(item))
            if roi is None:
                return
            menu = QMenu(self)
            menu.setToolTipsVisible(True)
            # ROI visibility and deletion actions
            action_hide = QAction("Hide ROI", self)
            action_hide.triggered.connect(lambda: self.roi_manager.set_roi_visibility(roi, False))
            menu.addAction(action_hide)
            action_delete = QAction("Delete ROI", self)
            action_delete.triggered.connect(lambda: self.roi_manager.delete_roi(roi))
            menu.addAction(action_delete)
            menu.addSeparator()
            action_save_to = QAction("Save To…", self)
            action_save_to.setToolTip(
                "Save an independent copy to selected files or a folder")
            action_save_to.triggered.connect(
                lambda: self.roi_manager.save_roi_to_destination(roi))
            menu.addAction(action_save_to)
            source = self.roi_manager.get_roi_source(roi)
            is_batch = bool(source.get('batch_id'))
            action_save_batch = QAction(
                "Save Batch" if is_batch else "Save as Batch…", self)
            action_save_batch.setToolTip(
                "Save current geometry to every linked file"
                if is_batch else
                "Link this ROI across files; changes save only when Save Batch is clicked")
            if is_batch:
                action_save_batch.triggered.connect(
                    lambda: self.roi_manager.save_batch_roi(roi))
            else:
                action_save_batch.triggered.connect(
                    lambda: self.roi_manager.save_roi_to_destination(roi, as_batch=True))
            menu.addAction(action_save_batch)
            if source.get('batch_id'):
                action_save_batch_to = QAction("Save Batch To…", self)
                action_save_batch_to.setToolTip(
                    "Reselect the files or folder controlled by this batch")
                action_save_batch_to.triggered.connect(
                    lambda: self.roi_manager.save_batch_to_destination(roi))
                menu.addAction(action_save_batch_to)
                action_detach = QAction("Detach from Batch", self)
                action_detach.setToolTip(
                    "Keep this file's ROI but stop updating it with the batch")
                action_detach.triggered.connect(
                    lambda: self.roi_manager.detach_roi_from_batch(roi))
                menu.addAction(action_detach)
            menu.addSeparator()
            action_plot = QAction("Open ROI Plot", self)
            action_plot.triggered.connect(lambda: self.open_roi_plot_dock(roi))
            menu.addAction(action_plot)
            # Open ROI Plot dock in DockWindow
            action_plot_dock_window = QAction("Open ROI Plot Dock (Window)", self)
            action_plot_dock_window.triggered.connect(lambda: self.open_roi_plot_dock_in_window(roi))
            menu.addAction(action_plot_dock_window)
            # Also provide ROI Math dock
            action_math_dock = QAction("Open ROI Math Dock", self)
            action_math_dock.triggered.connect(lambda: self.open_roi_math_dock(roi))
            menu.addAction(action_math_dock)
            # Open ROI Math dock in DockWindow
            action_math_dock_window = QAction("Open ROI Math Dock (Window)", self)
            action_math_dock_window.triggered.connect(lambda: self.open_roi_math_dock_in_window(roi))
            menu.addAction(action_math_dock_window)
            menu.exec_(self.roi_list.mapToGlobal(position))
        except Exception as e:
            self.update_status(f"Error showing ROI context menu: {e}")

    def open_roi_plot(self, roi):
        """Open a modeless window displaying a 1D plot of the selected ROI region."""
        try:
            frame_data = self.get_current_frame_data()
            if frame_data is None:
                QMessageBox.information(self, "ROI Plot", "No image data available.")
                return
            # Compute ROI bounds
            pos = roi.pos()
            size = roi.size()
            x0 = max(0, int(pos.x()))
            y0 = max(0, int(pos.y()))
            w = max(1, int(size.x()))
            h = max(1, int(size.y()))
            height, width = frame_data.shape
            x1 = min(width, x0 + w)
            y1 = min(height, y0 + h)
            if x0 >= x1 or y0 >= y1:
                QMessageBox.information(self, "ROI Plot", "ROI area is empty or out of bounds.")
                return
            sub = frame_data[y0:y1, x0:x1]
            # Create and show the 1D plot dialog (modeless)
            try:
                from dashpva.viewer.workbench.rois.roi_plot_dialog import ROIPlotDialog
            except Exception:
                ROIPlotDialog = None
            if ROIPlotDialog is None:
                QMessageBox.warning(self, "ROI Plot", "ROIPlotDialog not available.")
                return
            # Keep a reference to avoid GC
            if not hasattr(self, '_roi_plot_dialogs'):
                self._roi_plot_dialogs = []
            dlg = ROIPlotDialog(self, sub)
            dlg.setWindowTitle(f"ROI: {self.get_roi_name(roi)}")
            dlg.resize(600, 500)
            # Wire ROI & frame changes to update dialog data
            def _update_dialog_data():
                try:
                    frame = self.get_current_frame_data()
                except Exception:
                    frame = None
                if frame is None:
                    return
                sub_img = None
                try:
                    image_item = getattr(self.image_view, 'imageItem', None) if hasattr(self, 'image_view') else None
                    if image_item is not None:
                        sub_img = roi.getArrayRegion(frame, image_item)
                        if sub_img is not None and hasattr(sub_img, 'ndim') and sub_img.ndim > 2:
                            sub_img = np.squeeze(sub_img)
                except Exception:
                    sub_img = None
                if sub_img is None or int(getattr(sub_img, 'size', 0)) == 0:
                    # Fallback to axis-aligned bbox
                    pos = roi.pos()
                    size = roi.size()
                    x0 = max(0, int(pos.x()))
                    y0 = max(0, int(pos.y()))
                    w = max(1, int(size.x()))
                    h = max(1, int(size.y()))
                    hgt, wid = frame.shape
                    x1 = min(wid, x0 + w)
                    y1 = min(hgt, y0 + h)
                    if x0 < x1 and y0 < y1:
                        sub_img = frame[y0:y1, x0:x1]
                if sub_img is not None and int(getattr(sub_img, 'size', 0)) > 0:
                    try:
                        dlg.update_roi_data(sub_img)
                    except Exception:
                        pass
            try:
                if hasattr(roi, 'sigRegionChanged'):
                    roi.sigRegionChanged.connect(_update_dialog_data)
                if hasattr(roi, 'sigRegionChangeFinished'):
                    roi.sigRegionChangeFinished.connect(_update_dialog_data)
            except Exception:
                pass
            try:
                if hasattr(self, 'frame_spinbox'):
                    self.frame_spinbox.valueChanged.connect(lambda _: _update_dialog_data())
            except Exception:
                pass
            dlg.show()
            # Track alive dialogs
            self._roi_plot_dialogs.append(dlg)
        except Exception as e:
            self.update_status(f"Error opening ROI plot: {e}")

    def open_roi_math_dock(self, roi):
        """Open a dockable ROI Math window on the right dock area."""
        try:
            # Ensure ROI exists
            if roi is None:
                QMessageBox.information(self, "ROI Math", "No ROI selected.")
                return
            # Import the ROIMathDock
            try:
                from dashpva.viewer.workbench.rois.roi_math_dock import ROIMathDock
            except Exception:
                ROIMathDock = None
            if ROIMathDock is None:
                QMessageBox.warning(self, "ROI Math", "ROIMathDock not available.")
                return
            # Create and add the dock widget
            dock_title = f"ROI Math: {self.get_roi_name(roi)}"
            dock = ROIMathDock(self, dock_title, self, roi)
            self.addDockWidget(Qt.RightDockWidgetArea, dock)
            # Register toggle under Windows->2d submenu
            try:
                self.add_dock_toggle_action(dock, dock_title, segment_name="2d")
            except Exception:
                pass
            dock.show()
            # Track alive docks
            if not hasattr(self, '_roi_math_dock_widgets'):
                self._roi_math_dock_widgets = []
            self._roi_math_dock_widgets.append(dock)
            try:
                if not hasattr(self, 'roi_math_docks_by_roi_id') or self.roi_math_docks_by_roi_id is None:
                    self.roi_math_docks_by_roi_id = {}
                self.roi_math_docks_by_roi_id.setdefault(id(roi), []).append(dock)
            except Exception:
                pass
        except Exception as e:
            self.update_status(f"Error opening ROI Math dock: {e}")

    def open_roi_plot_dock(self, roi):
        """Open a dockable 1D plot of the selected ROI region on the right dock area."""
        try:
            frame_data = self.get_current_frame_data()
            if frame_data is None:
                QMessageBox.information(self, "ROI Plot", "No image data available.")
                return
            # Compute ROI bounds
            pos = roi.pos()
            size = roi.size()
            x0 = max(0, int(pos.x()))
            y0 = max(0, int(pos.y()))
            w = max(1, int(size.x()))
            h = max(1, int(size.y()))
            height, width = frame_data.shape
            x1 = min(width, x0 + w)
            y1 = min(height, y0 + h)
            if x0 >= x1 or y0 >= y1:
                QMessageBox.information(self, "ROI Plot", "ROI area is empty or out of bounds.")
                return
            frame_data[y0:y1, x0:x1]
            # Create and add the dock widget
            try:
                from dashpva.viewer.workbench.rois.roi_plot_dock import ROIPlotDock
            except Exception:
                ROIPlotDock = None
            if ROIPlotDock is None:
                QMessageBox.warning(self, "ROI Plot", "ROIPlotDock not available.")
                return
            dock_title = f"ROI: {self.get_roi_name(roi)}"
            dock = ROIPlotDock(self, dock_title, self, roi)
            self.addDockWidget(Qt.RightDockWidgetArea, dock)
            # Register toggle under Windows->2d submenu
            try:
                self.add_dock_toggle_action(dock, dock_title, segment_name="2d")
            except Exception:
                pass
            dock.show()
            # Track alive docks
            if not hasattr(self, '_roi_plot_dock_widgets'):
                self._roi_plot_dock_widgets = []
            self._roi_plot_dock_widgets.append(dock)
            try:
                if not hasattr(self, 'roi_plot_docks_by_roi_id') or self.roi_plot_docks_by_roi_id is None:
                    self.roi_plot_docks_by_roi_id = {}
                self.roi_plot_docks_by_roi_id.setdefault(id(roi), []).append(dock)
            except Exception:
                pass
        except Exception as e:
            self.update_status(f"Error opening ROI plot dock: {e}")


    def create_dock_window_and_show(self):
        """Create a new modeless empty window to host dockables later."""
        try:
            # Enforce a cap of 2 additional windows
            try:
                if len(self._dock_windows) >= 2:
                    QMessageBox.information(self, "Add Window", "Maximum of 2 additional windows is reached.")
                    return
            except Exception:
                # If something goes wrong reading the count, continue to attempt creation
                pass

            win = DockWindow(self, title="Dock Window", width=1000, height=700)
            # Keep reference to prevent garbage collection while open
            self._dock_windows.append(win)

            # Wire destroyed hook: remove from list and notify dock to refresh count/labels
            try:
                def _on_win_destroyed(_obj=None):
                    try:
                        if win in self._dock_windows:
                            self._dock_windows.remove(win)
                    except Exception:
                        pass
                    # Notify dock about count change
                    try:
                        self._notify_add_window_count_changed()
                    except Exception:
                        pass
                win.destroyed.connect(_on_win_destroyed)
            except Exception:
                pass

            # Show modeless and bring to foreground
            win.show()
            try:
                win.raise_()
                win.activateWindow()
            except Exception:
                pass

            # Notify dock after creation
            try:
                self._notify_add_window_count_changed()
            except Exception:
                pass
        except Exception as e:
            self.update_status(f"Error creating Dock Window: {e}")

    # --- DockWindow helpers (no BaseDock/global menu changes) ---
    def get_first_dock_window(self):
        """Return the first available DockWindow if one exists, else None."""
        try:
            wins = getattr(self, "_dock_windows", None)
            if isinstance(wins, (list, tuple)) and len(wins) > 0:
                # Prefer a visible/valid window
                for w in wins:
                    try:
                        if w is not None and not w.isHidden():
                            return w
                    except Exception:
                        # Fallback: return the first non-None even if we cannot query visibility
                        if w is not None:
                            return w
                # If all hidden or checks failed, return the most recent one
                return wins[-1]
        except Exception:
            pass
        return None

    def get_or_create_dock_window(self):
        """Return an existing DockWindow or create one using create_dock_window_and_show()."""
        try:
            win = self.get_first_dock_window()
            if win is not None:
                try:
                    # Bring to front if possible
                    if hasattr(win, "show_and_focus"):
                        win.show_and_focus()
                    else:
                        win.show()
                        win.raise_()
                        win.activateWindow()
                except Exception:
                    pass
                return win
            # None found -> create one on demand
            self.create_dock_window_and_show()
            try:
                wins = getattr(self, "_dock_windows", None)
                if isinstance(wins, (list, tuple)) and len(wins) > 0:
                    return wins[-1]
            except Exception:
                pass
            return None
        except Exception:
            return None

    def _notify_add_window_count_changed(self):
        """Notify the Add Window dock (if present) that the window count changed."""
        try:
            if hasattr(self, 'add_window_dock') and self.add_window_dock is not None:
                try:
                    self.add_window_dock.refresh_counts()
                except Exception:
                    pass
        except Exception:
            pass

    # --- ROI docks in separate DockWindow ---
    def open_roi_plot_dock_in_window(self, roi):
        """Open the ROI Plot dock inside a DockWindow (creates one on demand)."""
        try:
            if roi is None:
                QMessageBox.information(self, "ROI Plot", "No ROI selected.")
                return
            win = self.get_or_create_dock_window()
            if win is None:
                QMessageBox.information(self, "ROI Plot", "Could not open or create a Dock Window.")
                return
            try:
                from dashpva.viewer.workbench.rois.roi_plot_dock import ROIPlotDock
            except Exception:
                ROIPlotDock = None
            if ROIPlotDock is None:
                QMessageBox.warning(self, "ROI Plot", "ROIPlotDock not available.")
                return
            dock_title = f"ROI: {self.get_roi_name(roi)}"
            dock = ROIPlotDock(win, dock_title, self, roi)
            try:
                win.addDockWidget(Qt.RightDockWidgetArea, dock)
            except Exception:
                # Best effort: show without docking if addDockWidget fails
                pass
            dock.show()
            # Track alive docks for title/refresh updates
            try:
                if not hasattr(self, '_roi_plot_dock_widgets') or self._roi_plot_dock_widgets is None:
                    self._roi_plot_dock_widgets = []
                self._roi_plot_dock_widgets.append(dock)
                if not hasattr(self, 'roi_plot_docks_by_roi_id') or self.roi_plot_docks_by_roi_id is None:
                    self.roi_plot_docks_by_roi_id = {}
                self.roi_plot_docks_by_roi_id.setdefault(id(roi), []).append(dock)
            except Exception:
                pass
        except Exception as e:
            self.update_status(f"Error opening ROI Plot dock in window: {e}")

    def open_roi_math_dock_in_window(self, roi):
        """Open the ROI Math dock inside a DockWindow (creates one on demand)."""
        try:
            if roi is None:
                QMessageBox.information(self, "ROI Math", "No ROI selected.")
                return
            win = self.get_or_create_dock_window()
            if win is None:
                QMessageBox.information(self, "ROI Math", "Could not open or create a Dock Window.")
                return
            try:
                from dashpva.viewer.workbench.rois.roi_math_dock import ROIMathDock
            except Exception:
                ROIMathDock = None
            if ROIMathDock is None:
                QMessageBox.warning(self, "ROI Math", "ROIMathDock not available.")
                return
            dock_title = f"ROI Math: {self.get_roi_name(roi)}"
            dock = ROIMathDock(win, dock_title, self, roi)
            try:
                win.addDockWidget(Qt.RightDockWidgetArea, dock)
            except Exception:
                pass
            dock.show()
            # Track alive docks
            try:
                if not hasattr(self, '_roi_math_dock_widgets') or self._roi_math_dock_widgets is None:
                    self._roi_math_dock_widgets = []
                self._roi_math_dock_widgets.append(dock)
                if not hasattr(self, 'roi_math_docks_by_roi_id') or self.roi_math_docks_by_roi_id is None:
                    self.roi_math_docks_by_roi_id = {}
                self.roi_math_docks_by_roi_id.setdefault(id(roi), []).append(dock)
            except Exception:
                pass
        except Exception as e:
            self.update_status(f"Error opening ROI Math dock in window: {e}")

    def get_roi_name(self, roi):
        try:
            # Prefer ROIManager's naming to keep everything in sync (including renames)
            if hasattr(self, 'roi_manager') and self.roi_manager is not None:
                try:
                    return self.roi_manager.get_roi_name(roi)
                except Exception:
                    pass
            # Fallback to local mapping
            name = self.roi_names.get(id(roi))
            if name:
                return name
            idx = 1
            if hasattr(self, 'rois') and roi in self.rois:
                idx = self.rois.index(roi) + 1
            name = f"ROI {idx}"
            self.roi_names[id(roi)] = name
            return name
        except Exception:
            return "ROI"

    def rename_roi(self, roi):
        """Delegate to ROIManager."""
        try:
            self.roi_manager.rename_roi(roi)
        except Exception as e:
            self.update_status(f"Error renaming ROI: {e}")

    def update_roi_plot_dock_title(self, roi):
        try:
            name = self.get_roi_name(roi)
            title = f"ROI: {name}"
            try:
                docks = self.roi_plot_docks_by_roi_id.get(id(roi), []) if hasattr(self, 'roi_plot_docks_by_roi_id') else []
            except Exception:
                docks = []
            for dock in list(docks):
                try:
                    dock.setWindowTitle(title)
                except Exception:
                    pass
        except Exception:
            pass

    def ensure_stats_row_for_roi(self, roi):
        try:
            if id(roi) in self.stats_row_by_roi_id:
                return self.stats_row_by_roi_id[id(roi)]
            if not hasattr(self, 'roi_stats_table') or self.roi_stats_table is None:
                return None
            row = self.roi_stats_table.rowCount()
            self.roi_stats_table.insertRow(row)
            self.stats_row_by_roi_id[id(roi)] = row
            # set name cell
            name = self.get_roi_name(roi)
            self.roi_stats_table.setItem(row, 0, QTableWidgetItem(name))
            return row
        except Exception:
            return None

    def update_stats_table_for_roi(self, roi, stats):
        try:
            row = self.ensure_stats_row_for_roi(roi)
            if row is None:
                return
            # name cell keep in sync
            self.roi_stats_table.setItem(row, 0, QTableWidgetItem(self.get_roi_name(roi)))
            # fill numeric cells with xywh at the end
            self.roi_stats_table.setItem(row, 1, QTableWidgetItem(f"{stats['sum']:.3f}"))
            self.roi_stats_table.setItem(row, 2, QTableWidgetItem(f"{stats['min']:.3f}"))
            self.roi_stats_table.setItem(row, 3, QTableWidgetItem(f"{stats['max']:.3f}"))
            self.roi_stats_table.setItem(row, 4, QTableWidgetItem(f"{stats['mean']:.3f}"))
            self.roi_stats_table.setItem(row, 5, QTableWidgetItem(f"{stats['std']:.3f}"))
            self.roi_stats_table.setItem(row, 6, QTableWidgetItem(str(stats['count'])))
            self.roi_stats_table.setItem(row, 7, QTableWidgetItem(str(stats['x'])))
            self.roi_stats_table.setItem(row, 8, QTableWidgetItem(str(stats['y'])))
            self.roi_stats_table.setItem(row, 9, QTableWidgetItem(str(stats['w'])))
            self.roi_stats_table.setItem(row, 10, QTableWidgetItem(str(stats['h'])))
        except Exception:
            pass

    def on_rois_dock_visibility_changed(self, visible):
        try:
            if hasattr(self, 'action_show_rois_dock'):
                self.action_show_rois_dock.setChecked(bool(visible))
        except Exception:
            pass

    def closeEvent(self, event):
        """Close all secondary dock windows before the workbench exits."""
        for win in list(getattr(self, '_dock_windows', [])):
            try:
                win.close()
            except Exception:
                pass
        super().closeEvent(event)

    def remote_commands(self) -> dict:
        return workbench_commands(self)

    def session_paths(self) -> list:
        """The data tree's loaded files and folders, top to bottom."""
        kinds = {"folder_section": "folder", "file_root": "file"}
        entries = []
        for i in range(self.tree_data.topLevelItemCount()):
            item = self.tree_data.topLevelItem(i)
            kind = kinds.get(item.data(0, Qt.UserRole + 2))
            path = item.data(0, Qt.UserRole + 1)
            if kind and path:
                entries.append([kind, path])
        return entries

    def session_view(self) -> dict:
        """The open file and dataset, the analysis tab and the 2D frame being shown."""
        tabs = self.tabWidget_analysis
        spin = self.frame_spinbox
        return {
            "file": self.current_file_path,
            "dataset": self.selected_dataset_path,
            "tab": tabs.tabText(tabs.currentIndex()),
            "frame": spin.value() if spin is not None else None,
        }

    def restore_session_view(self, view: dict) -> None:
        """Reload the saved dataset like a double-click, then show its tab and frame once loaded."""
        self._populate_prepared_file(view.get("file"))
        item = self._find_dataset_item(view.get("file"), view.get("dataset"))
        if item is None:
            self._show_session_tab_and_frame(view)
            return
        self.tree_data.setCurrentItem(item)
        self._pending_session_view = view
        self._ensure_current_file_from_item(item)
        self.selected_dataset_path = item.data(0, 32)
        self.start_dataset_load(
            loaded_callback=self._apply_pending_session_view,
            failed_callback=self._clear_pending_session_view)

    def _populate_prepared_file(self, file_path):
        if not file_path:
            return
        iterator = QTreeWidgetItemIterator(self.tree_data)
        while iterator.value():
            item = iterator.value()
            if (
                item.data(0, Qt.UserRole + 2) == "file_root"
                and item.data(0, Qt.UserRole + 1) == file_path
            ):
                self._populate_prepared_hdf5_item(item)
                return
            iterator += 1

    @pyqtSlot(object)
    def _apply_pending_session_view(self, _data) -> None:
        view = getattr(self, "_pending_session_view", None)
        self._pending_session_view = None
        if view:
            self._show_session_tab_and_frame(view)

    @pyqtSlot(str)
    def _clear_pending_session_view(self, _message) -> None:
        self._pending_session_view = None

    def _find_dataset_item(self, file_path, dataset_path):
        """The tree item for ``dataset_path`` inside the file root for ``file_path``, or None."""
        if not file_path or not dataset_path:
            return None
        it = QTreeWidgetItemIterator(self.tree_data)
        while it.value():
            item = it.value()
            if item.data(0, 32) == dataset_path:  # the tree keeps dataset paths in role 32
                root = item
                while root is not None and root.data(0, Qt.UserRole + 2) != "file_root":
                    root = root.parent()
                if root is not None and root.data(0, Qt.UserRole + 1) == file_path:
                    return item
            it += 1
        return None

    def _show_session_tab_and_frame(self, view: dict) -> None:
        tabs = self.tabWidget_analysis
        for i in range(tabs.count()):
            if tabs.tabText(i) == view.get("tab"):
                tabs.setCurrentIndex(i)
                break
        spin = self.frame_spinbox
        if spin is not None and view.get("frame") is not None:
            spin.setValue(int(view["frame"]))

    def restore_session_path_order(self, entries: list) -> None:
        """Put restored top-level items back in their saved order."""
        by_path = {}
        while self.tree_data.topLevelItemCount():
            item = self.tree_data.takeTopLevelItem(0)
            by_path[item.data(0, Qt.UserRole + 1)] = item
        for _kind, path in entries:
            item = by_path.pop(path, None)
            if item is not None:
                self.tree_data.addTopLevelItem(item)
        for item in by_path.values():
            self.tree_data.addTopLevelItem(item)

    def setup_workbench_connections(self):
        """Set up connections specific to the workbench."""
        # Tree widget connections
        if hasattr(self, 'tree_data'):
            self.tree_data.itemClicked.connect(self.on_tree_item_clicked)
            self.tree_data.itemDoubleClicked.connect(self.on_tree_item_double_clicked)
            self.tree_data.setContextMenuPolicy(Qt.CustomContextMenu)
            self.tree_data.customContextMenuRequested.connect(self.show_context_menu)

        # View menu actions
        if hasattr(self, 'actionCollapseAll'):
            self.actionCollapseAll.triggered.connect(self.collapse_all)
        if hasattr(self, 'actionExpandAll'):
            self.actionExpandAll.triggered.connect(self.expand_all)

        # Windows menu: add toggles to show/hide docks, with room for future items
        # try:
        #     windows_menu = None
        #     if hasattr(self, 'menuBar') and self.menuBar is not None:
        #         try:
        #             windows_menu = self.menuBar.addMenu("Windows")
        #         except Exception:
        #             windows_menu = QMenu("Windows", self)
        #             try:
        #                 self.menuBar().addMenu(windows_menu)
        #             except Exception:
        #                 pass
        #     else:
        #         windows_menu = QMenu("Windows", self)
        #         try:
        #             self.menuBar().addMenu(windows_menu)
        #         except Exception:
        #             pass


        #         # Open ROI Math dock for the active ROI
        #         self.action_open_roi_math_dock = QAction("ROI Math (Active ROI)", self)
        #         self.action_open_roi_math_dock.setToolTip("Open ROI Math dock for the currently active ROI")
        #         self.action_open_roi_math_dock.triggered.connect(lambda: hasattr(self, 'current_roi') and self.open_roi_math_dock(self.current_roi))
        #         windows_menu.addAction(self.action_open_roi_math_dock)

        #         # Add Window: open an empty, modeless window for dockables
        #         self.action_add_window = QAction("Add Window", self)
        #         self.action_add_window.setToolTip("Open a new empty window for dockable tools")
        #         self.action_add_window.triggered.connect(self.create_dock_window_and_show)
        #         windows_menu.addAction(self.action_add_window)
        # except Exception:
        #     pass

        # Set up default splitter sizes
        self.setup_default_splitter_sizes()

        # Initialize file info text box
        self.initialize_file_info_display()

    def setup_default_splitter_sizes(self):
        """Set default splitter sizes for the horizontal splitter."""
        if hasattr(self, 'mainSplitter'):
            # Calculate 15% of window width for data structure panel
            window_width = self.width()
            data_panel_width = int(window_width * 0.15)
            analysis_panel_width = window_width - data_panel_width

            # Set the horizontal splitter sizes
            self.mainSplitter.setSizes([data_panel_width, analysis_panel_width])

    def initialize_file_info_display(self):
        """Initialize the file information display."""
        if hasattr(self, 'file_info_text'):
            self.update_file_info_display("No file loaded", {})

            # Fallback to keeping the placeholder if setup fails

    # === File type helpers ===
    def _is_hdf5_path(self, file_path: str) -> bool:
        try:
            ext = str(Path(file_path).suffix or "").lower()
            return ext in (".h5", ".hdf5")
        except Exception:
            return False

    def _is_image_path(self, file_path: str) -> bool:
        try:
            ext = str(Path(file_path).suffix or "").lower()
            return ext in (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
        except Exception:
            return False


    # === File loading override ===
    def load_file_content(self, file_path: str):
        """Load content for the selected file.

        Supports HDF5 files (adds to tree) and common image formats (loads directly into 2D view).
        """
        try:
            if not isinstance(file_path, str) or not os.path.exists(file_path):
                QMessageBox.critical(self, "Open File", "Selected file does not exist.")
                return

            # Store current path
            self.current_file_path = file_path

            # Clear previous visualizations
            try:
                self.clear_2d_plot()
            except Exception:
                pass
            try:
                self.clear_3d_plot()
            except Exception:
                pass
            self.selected_dataset_path = None

            # Branch by file type
            if self._is_hdf5_path(file_path):
                # Add HDF5 to tree and show default info
                try:
                    self.load_single_h5_file(file_path)
                except Exception as e:
                    QMessageBox.critical(self, "Open HDF5", f"Failed to load HDF5 file: {e}")
                    self.update_status("Failed to load file", level='error')
                    return


                if hasattr(self, 'file_status_label'):
                    self.file_status_label.setText(f"HDF5 file loaded: {os.path.basename(file_path)}")
                if hasattr(self, 'dataset_info_text'):
                    self.dataset_info_text.setPlainText("Select a dataset from the tree to view detailed information.")

                # Update file info panel
                self.update_file_info_display(file_path)
                self.update_status("HDF5 File Loaded Successfully")
                return

            if self._is_image_path(file_path):
                data = self._load_image_file(file_path)
                if data is None or int(getattr(data, 'size', 0)) == 0:
                    QMessageBox.warning(self, "Open Image", "Failed to load image data from file.")
                    self.update_status("Failed to load image", level='error')
                    return
                # Add image to tree for visibility in data structure
                try:
                    self.add_single_image_file(file_path, data)
                except Exception:
                    # Non-fatal if tree add fails
                    pass
                # Display the image or stack in 2D viewer
                self.display_2d_data(data)
                if hasattr(self, 'tabWidget_analysis'):
                    try:
                        self._select_2d_tab()
                    except Exception:
                        pass
                # Basic info text
                if hasattr(self, 'dataset_info_text'):
                    try:
                        shp = tuple(map(int, getattr(data, 'shape', ())))
                        info = [f"Image file: {os.path.basename(file_path)}",
                                f"Shape: {shp}",
                                f"Data Type: {getattr(data, 'dtype', '')}",
                                f"Size: {int(getattr(data, 'size', 0)):,} elements"]
                        self.dataset_info_text.setPlainText("\n".join(info))
                    except Exception:
                        pass
                if hasattr(self, 'file_status_label'):
                    self.file_status_label.setText(f"Image loaded: {os.path.basename(file_path)}")
                # Update generic file info without forcing HDF5 read
                self.update_file_info_display(file_path)
                self.update_status("Image loaded successfully")
                return

            # Unsupported type: just show generic info
            self.update_file_info_display(file_path)
            QMessageBox.information(self, "Open File", "Unsupported file type for visualization.")
            self.update_status("Unsupported file type", level='warning')
        except Exception as e:
            QMessageBox.critical(self, "Open File", f"Failed to open file: {e}")
            self.update_status(f"Failed to open file: {e}", level='error')

    def _load_image_file(self, file_path: str):
        """Load an image file (.tif/.tiff/.png/.jpg/.jpeg/.bmp) into a numpy array.

        For multi-page TIFF, returns a 3D array (frames, H, W) if applicable.
        Color images (H, W, C) are converted to grayscale for 2D visualization.
        """
        try:
            ext = str(Path(file_path).suffix or "").lower()
            data = None
            # Prefer tifffile for TIFF
            if ext in (".tif", ".tiff"):
                try:
                    import tifffile as tiff
                    data = tiff.imread(file_path)
                except Exception:
                    data = None
            # Fallbacks for other formats
            if data is None:
                try:
                    from PIL import Image
                    img = Image.open(file_path)
                    # If RGB(A), convert to grayscale
                    if hasattr(img, 'mode') and img.mode in ("RGB", "RGBA", "P", "CMYK"):
                        try:
                            img = img.convert("L")
                        except Exception:
                            pass
                    data = np.asarray(img)
                except Exception:
                    data = None
            if data is None:
                try:
                    import imageio.v2 as iio
                    data = iio.imread(file_path)
                except Exception:
                    data = None

            if data is None:
                return None

            arr = np.asarray(data)
            # If color image HxWxC, convert to luminance
            if arr.ndim == 3 and arr.shape[-1] in (3, 4):
                try:
                    # Use ITU-R BT.709 luma coefficients
                    rgb = arr[..., :3].astype(np.float32)
                    arr = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
                except Exception:
                    # Fallback to single channel
                    arr = arr[..., 0]
            # Ensure float32 for visualization consistency
            try:
                arr = np.asarray(arr, dtype=np.float32)
            except Exception:
                pass
            # If single frame TIFF returned as (H,W), fine; if multi-page (N,H,W), fine.
            return arr
        except Exception as e:
            self.update_status(f"Error loading image file: {e}", level='error')
            return None

    def add_single_image_file(self, file_path: str, data=None):
        """Add a single image file as a root item in the data structure tree.

        Optionally provide loaded data to annotate shape.
        """
        try:
            if not hasattr(self, 'tree_data') or self.tree_data is None:
                return
            # Create root item
            name = os.path.basename(file_path)
            root_item = QTreeWidgetItem([name])
            root_item.setData(0, Qt.UserRole + 1, file_path)  # Store path
            root_item.setData(0, Qt.UserRole + 2, "file_root")
            # Mark as renderable by setting a child node with a label
            try:
                shape_str = ""
                if data is not None and hasattr(data, 'shape'):
                    shp = tuple(map(int, data.shape))
                    shape_str = f" (Shape: {shp})"
                child = QTreeWidgetItem([f"image{shape_str}"])
                # Store a synthetic path so double-click can detect image load
                child.setData(0, 32, "__image__")
                child.setData(0, Qt.UserRole + 3, True)  # renderable hint
                root_item.addChild(child)
            except Exception:
                pass
            # Insert at top
            self.tree_data.insertTopLevelItem(0, root_item)
            root_item.setExpanded(False)
        except Exception:
            pass

    # === Controls: 2D ===

    def setup_1d_workspace(self):
        """Set up the 1D workspace with PyQtGraph PlotItem."""
        try:
            self.plot_item_1d = pg.PlotItem()
            self.plot_widget_1d = pg.PlotWidget(plotItem=self.plot_item_1d)
            self.plot_item_1d.setLabel('bottom', 'Index')
            self.plot_item_1d.setLabel('left', 'Value')
            if hasattr(self, 'layout1DPlotHost'):
                self.layout1DPlotHost.addWidget(self.plot_widget_1d)
            else:
                print("Warning: layout1DPlotHost not found, 1D plot may not display correctly")

            # Vertical marker + slider to read off the y value at any index.
            self._x_1d = None
            self._y_1d = None
            self._marker_1d = pg.InfiniteLine(
                angle=90, movable=False, pen=pg.mkPen(color=(0, 200, 255), width=1))
            self._marker_1d.hide()
            self.plot_item_1d.addItem(self._marker_1d)

            slider_row = QWidget()
            slider_row.setObjectName("oneDSliderRow")
            row_lay = QHBoxLayout(slider_row)
            row_lay.setContentsMargins(6, 0, 6, 4)
            row_lay.setSpacing(8)
            self.slider_1d = QSlider(Qt.Horizontal)
            self.slider_1d.setObjectName("oneDValueSlider")
            self.slider_1d.setEnabled(False)
            self.label_1d_value = QLabel("")
            self.label_1d_value.setObjectName("oneDValueLabel")
            row_lay.addWidget(self.slider_1d, 1)
            row_lay.addWidget(self.label_1d_value)
            self.slider_1d.valueChanged.connect(self.on_1d_slider_changed)
            if hasattr(self, 'layout1DPlotHost'):
                self.layout1DPlotHost.addWidget(slider_row)

            self.clear_1d_plot()
            # Setup 1D controls connections (delegated)
            self.controls_1d.setup()
        except Exception as e:
            self.update_status(f"Error setting up 1D workspace: {e}")

    # === Controls: 1D ===
    def setup_controls_1d(self):
        """Set up connections for the 1D controls."""
        try:
            # Placeholder for future 1D controls (e.g., levels, scale, etc.)
            pass
        except Exception as e:
            self.update_status(f"Error setting up 1D connections: {e}")

    # === Controls: 3D ===
    def setup_controls_3d(self):
        raise NotImplementedError

    def setup_2d_file_display(self):
        """Set up the 2D file information display in the main workspace."""
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import (
            QGroupBox,
            QSplitter,
            QTabWidget,
            QTextEdit,
        )

        # Create a vertical splitter for the workspace
        self.workspace_splitter = QSplitter(Qt.Vertical)

        # Create top section for main workspace
        self.main_workspace_widget = QGroupBox()
        self.main_workspace_layout = QVBoxLayout(self.main_workspace_widget)

        # File status label at the top
        self.file_status_label = QLabel("No HDF5 file loaded")
        self.file_status_label.setObjectName("file_status_label")
        self.file_status_label.setAlignment(Qt.AlignCenter)
        self.main_workspace_layout.addWidget(self.file_status_label)

        # Add a spacer to push content to top
        from PyQt5.QtWidgets import QSizePolicy, QSpacerItem
        spacer = QSpacerItem(20, 40, QSizePolicy.Minimum, QSizePolicy.Expanding)
        self.main_workspace_layout.addItem(spacer)

        # Create bottom section for tabs (compact)
        self.info_tabs_widget = QGroupBox()
        self.info_tabs_layout = QVBoxLayout(self.info_tabs_widget)
        self.info_tabs_layout.setContentsMargins(6, 6, 6, 6)

        # Create tab widget with compact size
        self.info_tabs = QTabWidget()
        self.info_tabs.setObjectName("info_tabs")
        self.info_tabs.setMaximumHeight(150)

        # Dataset Information Tab
        self.dataset_info_text = QTextEdit()
        self.dataset_info_text.setReadOnly(True)
        self.dataset_info_text.setPlainText("Select a dataset from the tree to view detailed information.")

        # File Information Tab
        self.file_info_text = QTextEdit()
        self.file_info_text.setReadOnly(True)
        self.file_info_text.setPlainText("Load an HDF5 file to view file information.")

        # Add tabs
        self.info_tabs.addTab(self.dataset_info_text, "Dataset Info")
        self.info_tabs.addTab(self.file_info_text, "File Info")

        # Add tab widget to bottom container
        self.info_tabs_layout.addWidget(self.info_tabs)

        # Add widgets to splitter
        self.workspace_splitter.addWidget(self.main_workspace_widget)
        self.workspace_splitter.addWidget(self.info_tabs_widget)

        # Set splitter sizes (85% for main workspace, 15% for tabs)
        self.workspace_splitter.setSizes([850, 150])

        # Add the splitter to the analysis layout
        self.analysisLayout.addWidget(self.workspace_splitter)

    # === Supers: BaseWindow overrides ===
    def get_file_filters(self):
        """
        Get file filters for Workbench open/save dialogs.

        Returns:
            str: File filter string for QFileDialog
        """
        # Allow both HDF5 and common image formats in the file browser
        # so users can select .tif/.tiff and other images directly.
        return (
            "Data Files (*.h5 *.hdf5 *.tif *.tiff *.png *.jpg *.jpeg *.bmp);;"
            "HDF5 Files (*.h5 *.hdf5);;"
            "Image Files (*.tif *.tiff *.png *.jpg *.jpeg *.bmp);;"
            "All Files (*)"
        )

    def save_file_content(self, file_path):
        """
        Save analysis results.

        Args:
            file_path (str): Path to save the analysis to
        """
        try:
            self.update_status(f"Saving: {os.path.basename(file_path)}")

            # TODO: Implement actual save functionality
            # This would involve:
            # 1. Collecting current analysis state
            # 2. Saving results to HDF5 or other format
            # 3. Saving workspace configuration

            # Simulate save delay
            QTimer.singleShot(1000, lambda: self.update_status("Analysis Saved Successfully"))

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save analysis: {str(e)}")
            self.update_status("Failed to save file")

    def handle_save_shortcut(self) -> None:
        """Save the active Workbench ROI, or its linked batch, with Ctrl+S."""
        roi = getattr(self.roi_manager, 'current_roi', None) or self.current_roi
        if roi is None:
            self.update_status("Select an ROI before saving", level='warning')
            return
        source = self.roi_manager.get_roi_source(roi)
        if source.get('batch_id'):
            self.roi_manager.save_batch_roi(roi)
        else:
            self.roi_manager.save_roi(roi)

    def load_folder_content(self, folder_path):
        self._load_folder_content(folder_path)

    def restore_session(self):
        self._session_restore_load_all = self._always_load_all()
        try:
            view = json.loads(self._qsettings().value("session_view") or "{}")
        except (TypeError, ValueError):
            view = {}
        self._session_restore_active_file = view.get("file")
        super().restore_session()

    @staticmethod
    def _dataset_metadata_renderable(shape, dtype):
        if not np.issubdtype(dtype, np.number):
            return False
        if len(shape) >= 2:
            return True
        if len(shape) == 1 and shape[0] >= 100:
            side = int(np.sqrt(shape[0]))
            return side * side == shape[0]
        return False

    @classmethod
    def _inspect_hdf5_group(cls, group):
        nodes = []
        for key in group.keys():
            link = group.get(key, getlink=True)
            if isinstance(link, h5py.SoftLink):
                try:
                    full_path = group[key].name
                except Exception:
                    full_path = None
                nodes.append({
                    "text": f"{key} (SoftLink -> {link.path})",
                    "path": full_path,
                    "renderable": False,
                    "children": [],
                })
                continue
            item = group[key]
            if isinstance(item, h5py.Group):
                nodes.append({
                    "text": f"{key} (Group)",
                    "path": item.name,
                    "renderable": False,
                    "children": cls._inspect_hdf5_group(item),
                })
            elif isinstance(item, h5py.Dataset):
                shape = tuple(item.shape)
                shape_text = f"{shape}" if shape else "scalar"
                nodes.append({
                    "text": f"{key} (Dataset: {shape_text}, {item.dtype})",
                    "path": item.name,
                    "renderable": cls._dataset_metadata_renderable(shape, item.dtype),
                    "children": [],
                })
        return nodes

    @classmethod
    def _inspect_hdf5_file(cls, file_path):
        with h5py.File(file_path, 'r') as h5file:
            return cls._inspect_hdf5_group(h5file)

    @staticmethod
    def _inspect_image_shape(file_path):
        extension = Path(file_path).suffix.lower()
        if extension in ('.tif', '.tiff'):
            try:
                import tifffile
                with tifffile.TiffFile(file_path) as image:
                    return tuple(image.series[0].shape)
            except Exception:
                pass
        try:
            from PIL import Image
            with Image.open(file_path) as image:
                width, height = image.size
                return height, width
        except Exception:
            return None

    def prepare_session_entry(self, kind, path):
        if kind == "file" and self._is_hdf5_path(path):
            nodes = (
                self._inspect_hdf5_file(path)
                if path == self._session_restore_active_file else None)
            return "hdf5_file", path, nodes
        if kind != "folder":
            return super().prepare_session_entry(kind, path)

        patterns = (
            '*.h5', '*.hdf5', '*.H5', '*.HDF5', '*.tif', '*.tiff', '*.png',
            '*.jpg', '*.jpeg', '*.bmp', '*.TIF', '*.TIFF', '*.PNG', '*.JPG',
            '*.JPEG', '*.BMP')
        file_paths = []
        for pattern in patterns:
            file_paths.extend(glob.glob(os.path.join(path, pattern)))
        file_paths.sort()
        accepted = []
        skipped = []
        for file_path in file_paths:
            try:
                if self._session_restore_load_all or os.path.getsize(
                        file_path) < app_settings.SESSION_RESTORE_MAX_BYTES:
                    accepted.append(file_path)
                else:
                    skipped.append(file_path)
            except OSError:
                skipped.append(file_path)
        files = []
        for file_path in accepted:
            if self._is_hdf5_path(file_path):
                try:
                    metadata = (
                        self._inspect_hdf5_file(file_path)
                        if file_path == self._session_restore_active_file else None)
                    files.append(("hdf5", file_path, metadata))
                except Exception as exc:
                    files.append(("error", file_path, str(exc)))
            else:
                files.append(("image", file_path, self._inspect_image_shape(file_path)))
        return "folder", path, files, skipped

    def _add_prepared_hdf5(self, file_path, parent=None, nodes=None):
        root_item = QTreeWidgetItem([os.path.basename(file_path)])
        root_item.setData(0, Qt.UserRole + 1, file_path)
        root_item.setData(0, Qt.UserRole + 2, "file_root")
        root_item.setData(0, Qt.UserRole + 4, nodes if nodes is not None else True)
        if parent is None:
            self.tree_data.addTopLevelItem(root_item)
        else:
            parent.addChild(root_item)
        root_item.addChild(QTreeWidgetItem(["Loading structure..."]))
        root_item.setExpanded(False)

    def _populate_prepared_hdf5_item(self, item):
        prepared = item.data(0, Qt.UserRole + 4)
        if prepared is None:
            return
        if prepared is True:
            file_path = item.data(0, Qt.UserRole + 1)
            try:
                prepared = self._inspect_hdf5_file(file_path)
            except Exception as exc:
                item.takeChildren()
                item.addChild(QTreeWidgetItem([f"Could not read structure: {exc}"]))
                item.setData(0, Qt.UserRole + 4, None)
                return
        item.takeChildren()
        self._add_prepared_hdf5_nodes(item, prepared)
        item.setData(0, Qt.UserRole + 4, None)

    def _find_file_root(self, file_path):
        iterator = QTreeWidgetItemIterator(self.tree_data)
        while iterator.value():
            item = iterator.value()
            if (
                item.data(0, Qt.UserRole + 2) == "file_root"
                and item.data(0, Qt.UserRole + 1) == file_path
            ):
                return item
            iterator += 1
        return None

    def _add_prepared_hdf5_nodes(self, parent, nodes):
        for node in nodes:
            item = QTreeWidgetItem([node["text"]])
            item.setData(0, 32, node["path"])
            if node["renderable"]:
                item.setForeground(0, QBrush(QColor('blue')))
                item.setData(0, Qt.UserRole + 3, True)
            parent.addChild(item)
            self._add_prepared_hdf5_nodes(item, node["children"])

    def apply_session_entry(self, prepared):
        kind = prepared[0]
        if kind == "hdf5_file":
            _kind, file_path, nodes = prepared
            self._add_prepared_hdf5(file_path, nodes=nodes)
            return
        if kind != "folder":
            super().apply_session_entry(prepared)
            return

        _kind, folder_path, files, skipped = prepared
        folder_name = os.path.basename(folder_path)
        folder_item = QTreeWidgetItem([f"📁 {folder_name} ({len(files)} files)"])
        folder_item.setData(0, Qt.UserRole + 1, folder_path)
        folder_item.setData(0, Qt.UserRole + 2, "folder_section")
        self.tree_data.insertTopLevelItem(0, folder_item)
        loaded_count = 0
        for file_kind, file_path, metadata in files:
            if file_kind == "hdf5":
                self._add_prepared_hdf5(file_path, folder_item, metadata)
                loaded_count += 1
            elif file_kind == "image":
                root_item = QTreeWidgetItem([os.path.basename(file_path)])
                root_item.setData(0, Qt.UserRole + 1, file_path)
                root_item.setData(0, Qt.UserRole + 2, "file_root")
                shape_text = f" (Shape: {metadata})" if metadata else ""
                child = QTreeWidgetItem([f"image{shape_text}"])
                child.setData(0, 32, "__image__")
                child.setData(0, Qt.UserRole + 3, True)
                root_item.addChild(child)
                folder_item.addChild(root_item)
                loaded_count += 1
            else:
                self.update_status(
                    f"Failed to load {file_path}: {metadata}", level='warning')
        folder_item.setExpanded(True)
        self.tree_data.setCurrentItem(folder_item)
        if skipped:
            self.update_status(
                f"Skipped {len(skipped)} large or unavailable file(s) from {folder_name}",
                level='warning')
        else:
            self.update_status(f"Loaded {loaded_count} files from folder: {folder_name}")

    def _setup_session_restore_settings(self):
        settings_menu = QMenu("Settings", self)
        self.menuBar.addMenu(settings_menu)
        self.action_always_load_all = QAction("Always Load All", self)
        self.action_always_load_all.setCheckable(True)
        self.action_always_load_all.setStatusTip(
            "When unchecked, automatically restore only session files smaller than 2 GB")
        self.action_always_load_all.setChecked(self._always_load_all())
        self.action_always_load_all.toggled.connect(self._set_always_load_all)
        settings_menu.addAction(self.action_always_load_all)

    def _always_load_all(self):
        return self._qsettings().value(
            self._ALWAYS_LOAD_ALL_KEY, False, type=bool)

    def _set_always_load_all(self, checked):
        settings = self._qsettings()
        settings.setValue(self._ALWAYS_LOAD_ALL_KEY, bool(checked))
        settings.sync()
        mode = "all files" if checked else "files smaller than 2 GB"
        self.update_status(f"Next session restore will load {mode}")

    def should_restore_session_file(self, file_path):
        return (
            self._always_load_all()
            or BaseWindow.should_restore_session_file(self, file_path)
        )

    def _load_folder_content(self, folder_path):
        """
        Load all HDF5 files from a folder and organize them under a folder section.

        Args:
            folder_path (str): Path to the folder containing HDF5 files
        """
        try:
            # Update UI to show loading state
            folder_name = os.path.basename(folder_path)
            self.update_status(f"Loading folder: {folder_name}")

            # Check if this folder is already loaded to avoid duplicates
            if hasattr(self, 'tree_data'):
                for i in range(self.tree_data.topLevelItemCount()):
                    existing_item = self.tree_data.topLevelItem(i)
                    existing_type = existing_item.data(0, Qt.UserRole + 2)
                    existing_path = existing_item.data(0, Qt.UserRole + 1)
                    if existing_type == "folder_section" and existing_path == folder_path:
                        # Folder already loaded, just select it and return
                        self.tree_data.setCurrentItem(existing_item)
                        self.update_status(f"Folder already loaded: {folder_name}")
                        return

            # Find all HDF5 and common image files in the folder
            h5_patterns = ['*.h5', '*.hdf5', '*.H5', '*.HDF5']
            img_patterns = ['*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg', '*.bmp',
                            '*.TIF', '*.TIFF', '*.PNG', '*.JPG', '*.JPEG', '*.BMP']
            h5_files = []
            img_files = []
            for pattern in h5_patterns:
                h5_files.extend(glob.glob(os.path.join(folder_path, pattern)))
            for pattern in img_patterns:
                img_files.extend(glob.glob(os.path.join(folder_path, pattern)))

            if not h5_files and not img_files:
                QMessageBox.information(self, "No Files", "No supported files found in the selected folder.")
                self.update_status("No supported files found")
                return

            # Sort files for consistent ordering
            h5_files.sort()
            img_files.sort()
            # Create folder section header at the top
            total_files = len(h5_files) + len(img_files)
            folder_section_item = QTreeWidgetItem([f"📁 {folder_name} ({total_files} files)"])
            folder_section_item.setData(0, Qt.UserRole + 1, folder_path)  # Store folder path
            folder_section_item.setData(0, Qt.UserRole + 2, "folder_section")  # Mark as folder section

            # Insert at the top (index 0)
            self.tree_data.insertTopLevelItem(0, folder_section_item)

            # Load each supported file under the folder section
            loaded_count = 0
            for file_path in h5_files:
                try:
                    self.load_single_h5_file_under_section(file_path, folder_section_item)
                    loaded_count += 1
                except Exception as e:
                    self.update_status(f"Failed to load {file_path}: {e}")
                    continue
            for file_path in img_files:
                try:
                    self.add_image_file_under_section(file_path, folder_section_item)
                    loaded_count += 1
                except Exception as e:
                    self.update_status(f"Failed to add image {file_path}: {e}")
                    continue

            # Expand the folder section to show the files
            folder_section_item.setExpanded(True)

            # Select the folder section
            self.tree_data.setCurrentItem(folder_section_item)

            # Clear any existing visualizations
            self.clear_2d_plot()

            # Update workspace displays
            if hasattr(self, 'file_status_label'):
                self.file_status_label.setText(f"Folder loaded: {folder_name} ({loaded_count} files)")
            if hasattr(self, 'dataset_info_text'):
                self.dataset_info_text.setPlainText("Select a dataset from the tree to view detailed information.")

            self.update_status(f"Loaded {loaded_count} files from folder: {folder_name}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load folder: {str(e)}")
            self.update_status("Failed to load folder")

    # === Load utilities ===
    def _populate_tree_recursive(self, h5_group, parent_item):
        """
        Recursively populate the tree widget with HDF5 structure.

        Args:
            h5_group: HDF5 group or file object
            parent_item: QTreeWidgetItem to add children to
        """
        for key in h5_group.keys():
            # Detect soft links before h5py dereferences them
            try:
                link = h5_group.get(key, getlink=True)
            except Exception:
                link = None

            if isinstance(link, h5py.SoftLink):
                tree_item = QTreeWidgetItem([key])
                parent_item.addChild(tree_item)
                tree_item.setText(0, f"{key} (SoftLink -> {link.path})")
                try:
                    full_path = h5_group[key].name
                except Exception:
                    full_path = None
                tree_item.setData(0, 32, full_path)
                continue

            item = h5_group[key]

            # Create tree item
            tree_item = QTreeWidgetItem([key])
            parent_item.addChild(tree_item)

            # Store the full path as item data
            full_path = item.name
            tree_item.setData(0, 32, full_path)  # Qt.UserRole = 32

            if isinstance(item, h5py.Group):
                # It's a group, add group indicator and recurse
                tree_item.setText(0, f"{key} (Group)")
                self._populate_tree_recursive(item, tree_item)
            elif isinstance(item, h5py.Dataset):
                # It's a dataset, show shape and dtype info
                shape_str = f"{item.shape}" if item.shape else "scalar"
                dtype_str = str(item.dtype)
                tree_item.setText(0, f"{key} (Dataset: {shape_str}, {dtype_str})")
                # Color renderable datasets blue (similar to speckle_thing visual hint)
                if self.is_dataset_renderable(item):
                    tree_item.setForeground(0, QBrush(QColor('blue')))
                    tree_item.setData(0, Qt.UserRole + 3, True)

    def load_single_h5_file(self, file_path):
        """
        Load a single HDF5 file and add it to the tree.

        Args:
            file_path (str): Path to the HDF5 file
        """
        with h5py.File(file_path, 'r') as h5file:
            # Create root item for this file
            root_item = QTreeWidgetItem([os.path.basename(file_path)])
            root_item.setData(0, Qt.UserRole + 1, file_path)  # Store file path for removal
            root_item.setData(0, Qt.UserRole + 2, "file_root")  # Mark as file root
            self.tree_data.addTopLevelItem(root_item)

            # Recursively populate tree
            self._populate_tree_recursive(h5file, root_item)

            # Keep the root item collapsed by default
            root_item.setExpanded(False)

    def load_single_h5_file_under_section(self, file_path, parent_section):
        """
        Load a single HDF5 file and add it under a folder section.

        Args:
            file_path (str): Path to the HDF5 file
            parent_section (QTreeWidgetItem): Parent folder section item
        """
        with h5py.File(file_path, 'r') as h5file:
            # Create root item for this file under the section
            root_item = QTreeWidgetItem([os.path.basename(file_path)])
            root_item.setData(0, Qt.UserRole + 1, file_path)  # Store file path
            root_item.setData(0, Qt.UserRole + 2, "file_root")  # Mark as file root
            parent_section.addChild(root_item)

            # Recursively populate tree
            self._populate_tree_recursive(h5file, root_item)

            # Keep the root item collapsed by default
            root_item.setExpanded(False)

    def add_image_file_under_section(self, file_path, parent_section):
        """Add a single image file under a folder section in the data structure tree."""
        try:
            name = os.path.basename(file_path)
            root_item = QTreeWidgetItem([name])
            root_item.setData(0, Qt.UserRole + 1, file_path)
            root_item.setData(0, Qt.UserRole + 2, "file_root")
            # Optional child with basic info
            try:
                data = self._load_image_file(file_path)
            except Exception:
                data = None
            try:
                shape_str = ""
                if data is not None and hasattr(data, 'shape'):
                    shp = tuple(map(int, data.shape))
                    shape_str = f" (Shape: {shp})"
                child = QTreeWidgetItem([f"image{shape_str}"])
                child.setData(0, 32, "__image__")
                child.setData(0, Qt.UserRole + 3, True)
                root_item.addChild(child)
            except Exception:
                pass
            parent_section.addChild(root_item)
            root_item.setExpanded(False)
        except Exception:
            pass

    def is_dataset_renderable(self, dset):
        """Return True if dataset is numeric and can be rendered (2D/3D, or 1D perfect square)."""
        try:
            dtype = dset.dtype
            ndim = len(dset.shape)
            if np.issubdtype(dtype, np.number):
                if ndim >= 2:
                    return True
                if ndim == 1:
                    size = dset.size
                    if size >= 100:
                        side = int(np.sqrt(size))
                        return side * side == size
            return False
        except Exception:
            return False

    # Async dataset loader to prevent UI freeze
    class DatasetLoader(QObject):
        loaded = pyqtSignal(object)  # numpy array
        failed = pyqtSignal(str)

        def __init__(self, file_path, dataset_path, max_frames=100):
            super().__init__()
            self.file_path = file_path
            self.dataset_path = dataset_path
            self.max_frames = max_frames

        @pyqtSlot()
        def run(self):
            try:
                import h5py
                import numpy as np
                with h5py.File(self.file_path, 'r') as h5file:
                    if self.dataset_path not in h5file:
                        self.failed.emit("Dataset not found")
                        return
                    dset = h5file[self.dataset_path]
                    if not isinstance(dset, h5py.Dataset):
                        self.failed.emit("Selected item is not a dataset")
                        return

                    # Efficient loading to avoid blocking on huge datasets
                    if len(dset.shape) == 3:
                        max_frames = min(self.max_frames, dset.shape[0])
                        data = dset[:max_frames]
                    else:
                        # Guard against extremely large 2D datasets by center cropping
                        try:
                            estimated_size = dset.size * dset.dtype.itemsize
                        except Exception:
                            estimated_size = 0
                        if len(dset.shape) == 2 and estimated_size > 512 * 1024 * 1024:  # >512MB
                            h, w = dset.shape
                            ch = min(h, 2048)
                            cw = min(w, 2048)
                            y0 = max(0, (h - ch) // 2)
                            x0 = max(0, (w - cw) // 2)
                            data = dset[y0:y0+ch, x0:x0+cw]
                        else:
                            data = dset[...]

                    data = np.asarray(data, dtype=np.float32)
                    # Clean high values
                    high_mask = data > 5e6
                    if np.any(high_mask):
                        data[high_mask] = 0

                    # 1D handling: emit raw 1D data for dedicated 1D view
                    if data.ndim == 1:
                        # keep as 1D; no failure
                        pass

                    self.loaded.emit(data)
            except Exception as e:
                self.failed.emit(f"Error loading dataset: {e}")

    def load_dataset_robustly(self, dataset):
        """
        Load dataset with robust error handling and data cleaning like speckle_thing.py

        Args:
            dataset: h5py.Dataset object

        Returns:
            numpy.ndarray: Cleaned and processed data, or None if loading failed
        """
        try:
            self.update_status("Loading dataset...")

            # Load the data
            if len(dataset.shape) == 3:
                # For 3D datasets, load a reasonable number of frames (limit to 100 for memory)
                max_frames = min(100, dataset.shape[0])
                if max_frames < dataset.shape[0]:
                    self.update_status(f"Loading first {max_frames} frames of {dataset.shape[0]} total frames")
                data = dataset[:max_frames]
            else:
                # For 2D datasets, load all data
                data = dataset[...]

            # Convert to float32 for consistent processing
            data = np.asarray(data, dtype=np.float32)

            # Clean up data - set all values above 5e6 to zero (like speckle_thing.py)
            self.update_status("Cleaning data (setting values > 5e6 to zero)...")
            high_values_mask = data > 5e6
            if np.any(high_values_mask):
                num_cleaned = np.count_nonzero(high_values_mask)
                data[high_values_mask] = 0
                print(f"Cleaned {num_cleaned} pixels with values > 5e6")

            # Check for valid data
            if data.size == 0:
                self.update_status("Error: Dataset is empty")
                return None

            # Check for all-zero data
            if np.all(data == 0):
                self.update_status("Warning: All data values are zero")

            # 1D data: if perfect square and reasonably large, reshape to 2D; otherwise keep as 1D for 1D view
            if data.ndim == 1:
                side_length = int(np.sqrt(data.size))
                if data.size >= 100 and side_length * side_length == data.size:
                    data = data.reshape(side_length, side_length)
                    self.update_status(f"Reshaped 1D data to {side_length}x{side_length}")
                else:
                    self.update_status(f"Loaded 1D data of length {data.size}")
                    return data

            self.update_status(f"Successfully loaded data with shape {data.shape}")
            return data

        except Exception as e:
            error_msg = f"Error loading dataset robustly: {str(e)}"
            self.update_status(error_msg)
            print(error_msg)
            import traceback
            traceback.print_exc()
            return None

    def visualize_selected_dataset(self):
        """Load and plot the selected dataset; clear/render ROIs depending on dataset type (image vs ROI)."""
        if not self.current_file_path or not self.selected_dataset_path:
            print("[DEBUG] visualize_selected_dataset: no current_file_path or selected_dataset_path")
            return
        try:
            print(f"[DEBUG] visualize_selected_dataset: selected_dataset_path={self.selected_dataset_path}")
            sel_path = str(self.selected_dataset_path)
            is_image_data = sel_path.endswith("/entry/data/data") or sel_path == "/entry/data/data" or sel_path.endswith("entry/data/data")
            is_roi_data = sel_path.startswith("/entry/data/rois") or "/entry/data/rois/" in sel_path

            # Always clear existing ROI graphics before switching
            try:
                self.roi_manager.clear_all_rois()
            except Exception:
                pass

            # Reset the 2D view's ROI-axis overlay for any non-ROI path
            try:
                if self.tab_2d is not None:
                    self.tab_2d.reset_roi_axis()
            except Exception:
                pass

            if is_image_data:
                # Load original image dataset via HDF5Loader (preferred)
                valid = self.h5loader.validate_file(self.current_file_path)
                print(f"[DEBUG] HDF5Loader.validate_file -> {valid}")
                if not valid:
                    self.update_status(f"HDF5 validation failed: {self.h5loader.get_last_error()}")
                    return
                volume, vol_shape = self.h5loader.load_h5_volume_3d(self.current_file_path)
                print(f"[DEBUG] HDF5Loader.load_h5_volume_3d shape={getattr(volume,'shape',None)}")
                if volume is None or volume.size == 0:
                    self.update_status("No data in /entry/data/data")
                    return
                data = volume
                # Display image data
                self.display_2d_data(data)
                if hasattr(self, 'tabWidget_analysis'):
                    self._select_2d_tab()
                # Render ROIs associated with this dataset
                try:
                    self.roi_manager.clear_all_rois()
                    self.roi_manager.render_rois_for_dataset(self.current_file_path, '/entry/data/data')
                except Exception:
                    pass
            elif is_roi_data:
                # When clicking on an ROI dataset, clear existing ROI boxes and render the ROI dataset itself as the image
                with h5py.File(self.current_file_path, 'r') as h5f:
                    exists = self.selected_dataset_path in h5f
                    print(f"[DEBUG] ROI dataset exists in file? {exists}")
                    if not exists:
                        self.update_status("ROI dataset not found")
                        return
                    dset = h5f[self.selected_dataset_path]
                    if not isinstance(dset, h5py.Dataset):
                        self.update_status("Selected ROI item is not a dataset")
                        return
                    data = np.asarray(dset[...], dtype=np.float32)
                    # Read origin attributes for the axis toggle
                    try:
                        _roi_w = data.shape[-1] if data.ndim >= 1 else 1
                        _roi_h = data.shape[-2] if data.ndim >= 2 else 1
                        roi_origin = (
                            int(dset.attrs.get('x', 0)),
                            int(dset.attrs.get('y', 0)),
                            int(dset.attrs.get('w', _roi_w)),
                            int(dset.attrs.get('h', _roi_h)),
                        )
                    except Exception:
                        roi_origin = None
                # Display ROI-only data (2D or 3D with frames)
                if data.ndim >= 2 and np.issubdtype(data.dtype, np.number):
                    self.display_2d_data(data)
                    if hasattr(self, 'tabWidget_analysis'):
                        self._select_2d_tab()
                    # ROI-only view: no ROI boxes
                    try:
                        self.roi_manager.clear_all_rois()
                    except Exception:
                        pass
                    # Reveal the 2D view's dataset-coordinates toggle when an origin is available
                    try:
                        if self.tab_2d is not None:
                            self.tab_2d.set_roi_axis_origin(roi_origin)
                    except Exception:
                        pass
                    # No ROI overlays when viewing ROI-only dataset
                    self.update_status(f"Loaded ROI dataset: {self.selected_dataset_path}")
                else:
                    # Non-visualizable
                    self.clear_2d_plot()
                    self.update_status("ROI dataset loaded but not visualizable")
            else:
                # Fallback: open generic dataset directly
                with h5py.File(self.current_file_path, 'r') as h5file:
                    exists = self.selected_dataset_path in h5file
                    print(f"[DEBUG] Dataset exists in file? {exists}")
                    if not exists:
                        self.update_status("Dataset not found")
                        return
                    dataset = h5file[self.selected_dataset_path]
                    print(f"[DEBUG] Dataset type={type(dataset)} shape={getattr(dataset,'shape',None)}")
                    if not isinstance(dataset, h5py.Dataset):
                        self.update_status("Selected item is not a dataset")
                        return
                    data = self.load_dataset_robustly(dataset)
                    print(f"[DEBUG] load_dataset_robustly returned shape={getattr(data,'shape',None)}")
                    if data is None:
                        return
                if data.ndim >= 2 and np.issubdtype(data.dtype, np.number):
                    self.display_2d_data(data)
                    if hasattr(self, 'tabWidget_analysis'):
                        self._select_2d_tab()
                    # Render ROIs for this dataset if any
                    try:
                        self.roi_manager.clear_all_rois()
                        self.roi_manager.render_rois_for_dataset(self.current_file_path, self.selected_dataset_path)
                    except Exception:
                        pass
                elif data.ndim == 1:
                    self.display_1d_data(data)
                    self.update_status("Loaded 1D dataset")
                else:
                    self.clear_2d_plot()
                    self.update_status("Dataset loaded but not visualizable")
        except Exception as e:
            error_msg = f"Error loading dataset: {str(e)}"
            if hasattr(self, 'dataset_info_text'):
                self.dataset_info_text.setPlainText(error_msg)
            self.update_status(error_msg)

    def start_dataset_load(self, loaded_callback=None, failed_callback=None):
        """Create a worker thread to load dataset without blocking the UI."""
        try:
            self.update_status(f"Loading dataset: {self.selected_dataset_path}")
            self._dataset_thread = QThread()
            self._dataset_worker = self.DatasetLoader(self.current_file_path, self.selected_dataset_path)
            self._dataset_worker.moveToThread(self._dataset_thread)
            self._dataset_thread.started.connect(self._dataset_worker.run)
            self._dataset_worker.loaded.connect(self.on_dataset_loaded)
            self._dataset_worker.failed.connect(self.on_dataset_failed)
            if loaded_callback is not None:
                self._dataset_worker.loaded.connect(loaded_callback)
            if failed_callback is not None:
                self._dataset_worker.failed.connect(failed_callback)
            # Ensure thread quits after work
            self._dataset_worker.loaded.connect(self._dataset_thread.quit)
            self._dataset_worker.failed.connect(self._dataset_thread.quit)
            self._dataset_thread.start()
        except Exception as e:
            self.update_status(f"Error starting dataset load: {e}")

    @pyqtSlot(object)
    def on_dataset_loaded(self, data):
        """Handle dataset loaded event on main thread."""
        try:
            # Visualize data
            if data is None:
                self.update_status("Loaded empty dataset")
                return
            if data.ndim >= 2 and np.issubdtype(data.dtype, np.number):
                self.display_2d_data(data)
                # Load ROIs saved for this dataset (mirror the sync load path)
                try:
                    self.roi_manager.clear_all_rois()
                    self.roi_manager.render_rois_for_dataset(self.current_file_path, self.selected_dataset_path)
                except Exception:
                    pass
                if hasattr(self, 'tabWidget_analysis'):
                    self._select_2d_tab()
                # Build info
                info_lines = []
                info_lines.append(f"Dataset: {self.selected_dataset_path}")
                # Read original shape/dtype quickly
                try:
                    with h5py.File(self.current_file_path, 'r') as h5file:
                        dset = h5file[self.selected_dataset_path]
                        info_lines.append(f"Original Shape: {dset.shape}")
                        info_lines.append(f"Original Type: {dset.dtype}")
                except Exception:
                    pass
                info_lines.append(f"Loaded Shape: {data.shape}")
                info_lines.append(f"Data Type: {data.dtype}")
                info_lines.append(f"Size: {data.size:,} elements")
                info_lines.append("\nData Statistics:")
                info_lines.append(f"Min: {np.min(data):.6f}")
                info_lines.append(f"Max: {np.max(data):.6f}")
                info_lines.append(f"Mean: {np.mean(data):.6f}")
                info_lines.append(f"Std: {np.std(data):.6f}")
                # Memory usage
                mem_size = data.size * data.dtype.itemsize
                if mem_size < 1024:
                    mem_str = f"{mem_size} bytes"
                elif mem_size < 1024 * 1024:
                    mem_str = f"{mem_size / 1024:.1f} KB"
                elif mem_size < 1024 * 1024 * 1024:
                    mem_str = f"{mem_size / (1024 * 1024):.1f} MB"
                else:
                    mem_str = f"{mem_size / (1024 * 1024 * 1024):.1f} GB"
                info_lines.append(f"\nMemory Usage: {mem_str}")
                info_text = "\n".join(info_lines)
                if hasattr(self, 'dataset_info_text'):
                    self.dataset_info_text.setPlainText(info_text)
                if hasattr(self, 'file_status_label'):
                    self.file_status_label.setText(f"Loaded: {os.path.basename(self.selected_dataset_path)}")
                self.update_status(f"Loaded dataset: {self.selected_dataset_path}")
                try:
                    if hasattr(self, 'info_2d_dock') and self.info_2d_dock is not None:
                        self.info_2d_dock.refresh()
                except Exception:
                    pass
            else:
                if data.ndim == 1:
                    self.display_1d_data(data)
                    self.update_status("Loaded 1D dataset")
                    try:
                        if hasattr(self, 'info_2d_dock') and self.info_2d_dock is not None:
                            self.info_2d_dock.refresh()
                    except Exception:
                        pass
                else:
                    self.clear_2d_plot()
                    self.update_status("Dataset loaded but not visualizable")
        except Exception as e:
            self.update_status(f"Error handling loaded dataset: {e}")

    @pyqtSlot(str)
    def on_dataset_failed(self, message):
        """Handle dataset load failure."""
        try:
            if hasattr(self, 'dataset_info_text'):
                self.dataset_info_text.setPlainText(message)
            self.update_status(message)
            try:
                if hasattr(self, 'info_2d_dock') and self.info_2d_dock is not None:
                    self.info_2d_dock.refresh()
            except Exception:
                pass
        except Exception as e:
            self.update_status(f"Error updating failure status: {e}")

    def load_3d_data(self):
        """Delegate 3D data loading to Tab3D."""
        try:
            if hasattr(self, 'tab_3d') and self.tab_3d is not None:
                self.tab_3d.load_data()
        except Exception as e:
            self.update_status(f"Error loading 3D data: {e}")

    # === 2D Helpers ===
        



    # === Display transform and levels helpers ===





















    def clear_1d_plot(self):
        """Clear the 1D plot."""
        try:
            if hasattr(self, 'plot_item_1d'):
                self.plot_item_1d.clear()
            self._x_1d = None
            self._y_1d = None
            if hasattr(self, '_marker_1d'):
                self._marker_1d.hide()
            if hasattr(self, 'slider_1d'):
                self.slider_1d.blockSignals(True)
                self.slider_1d.setValue(0)
                self.slider_1d.setEnabled(False)
                self.slider_1d.blockSignals(False)
            if hasattr(self, 'label_1d_value'):
                self.label_1d_value.setText("")
        except Exception as e:
            self.update_status(f"Error clearing 1D plot: {e}")

    def on_1d_slider_changed(self, index):
        """Move the 1D marker to the selected index and show its y value."""
        try:
            if self._y_1d is None or len(self._y_1d) == 0:
                return
            index = max(0, min(int(index), len(self._y_1d) - 1))
            xval = float(self._x_1d[index])
            yval = float(self._y_1d[index])
            if hasattr(self, '_marker_1d'):
                self._marker_1d.setValue(xval)
                self._marker_1d.show()
            if hasattr(self, 'label_1d_value'):
                self.label_1d_value.setText(f"index {index}    y = {yval:.6g}")
        except Exception as e:
            self.update_status(f"Error updating 1D slider: {e}")

    def display_1d_data(self, data):
        """Display 1D numeric data in the 1D View."""
        try:
            if not hasattr(self, 'plot_item_1d'):
                print("Warning: 1D plot not initialized")
                return
            y = np.asarray(data, dtype=np.float32).ravel()
            x = np.arange(len(y))
            self._x_1d = x
            self._y_1d = y
            self.plot_item_1d.clear()
            self.plot_item_1d.plot(x, y, pen='y')
            # plot_item.clear() removed the marker — re-add and configure the slider
            if hasattr(self, '_marker_1d'):
                self.plot_item_1d.addItem(self._marker_1d)
            if hasattr(self, 'slider_1d'):
                n = len(y)
                self.slider_1d.blockSignals(True)
                self.slider_1d.setMinimum(0)
                self.slider_1d.setMaximum(max(0, n - 1))
                self.slider_1d.setValue(0)
                self.slider_1d.setEnabled(n > 0)
                self.slider_1d.blockSignals(False)
                if n > 0:
                    self.on_1d_slider_changed(0)
            # Switch to 1D view tab
            if hasattr(self, 'tabWidget_analysis'):
                for i in range(self.tabWidget_analysis.count()):
                    if self.tabWidget_analysis.tabText(i) == "1D View":
                        self.tabWidget_analysis.setCurrentIndex(i)
                        break
        except Exception as e:
            self.update_status(f"Error displaying 1D data: {e}")




    # === 3D Helpers ===
    def _set_3d_overlay(self, text: str):
        raise NotImplementedError

    def _debug_3d_state(self, tag: str = ""):
        raise NotImplementedError
    def clear_3d_plot(self):
        """Delegate 3D plot clearing to Tab3D."""
        try:
            if hasattr(self, 'tab_3d') and self.tab_3d is not None:
                self.tab_3d.clear_plot()
        except Exception as e:
            self.update_status(f"Error clearing 3D plot: {e}")

    def create_3d_from_2d(self, data):
        raise NotImplementedError

    def create_3d_from_3d(self, data):
        raise NotImplementedError



    def update_intensity_controls(self, data):
        """Update the intensity control ranges based on data."""
        try:
            min_val = int(np.min(data))
            max_val = int(np.max(data))

            if hasattr(self, 'sb_min_intensity_3d'):
                self.sb_min_intensity_3d.setRange(min_val - 1000, max_val + 1000)
                self.sb_min_intensity_3d.setValue(min_val)

            if hasattr(self, 'sb_max_intensity_3d'):
                self.sb_max_intensity_3d.setRange(min_val - 1000, max_val + 1000)
                self.sb_max_intensity_3d.setValue(max_val)

        except Exception as e:
            self.update_status(f"Error updating intensity controls: {e}")

    def apply_3d_visibility_settings(self):
        raise NotImplementedError

    def on_3d_colormap_changed(self, colormap_name):
        """Delegate 3D colormap change to Tab3D."""
        try:
            if hasattr(self, 'tab_3d') and self.tab_3d is not None:
                self.tab_3d.on_colormap_changed(colormap_name)
        except Exception as e:
            self.update_status(f"Error changing 3D colormap: {e}")

    def toggle_3d_volume(self, checked):
        """Delegate 3D volume visibility toggle to Tab3D."""
        try:
            if hasattr(self, 'tab_3d') and self.tab_3d is not None:
                self.tab_3d.toggle_volume(bool(checked))
        except Exception as e:
            self.update_status(f"Error toggling 3D volume: {e}")

    def toggle_3d_slice(self, checked):
        """Delegate 3D slice visibility toggle to Tab3D."""
        try:
            if hasattr(self, 'tab_3d') and self.tab_3d is not None:
                self.tab_3d.toggle_slice(bool(checked))
        except Exception as e:
            self.update_status(f"Error toggling 3D slice: {e}")

    def toggle_3d_pointer(self, checked):
        """Delegate 3D pointer visibility toggle to Tab3D."""
        try:
            if hasattr(self, 'tab_3d') and self.tab_3d is not None:
                self.tab_3d.toggle_pointer(bool(checked))
        except Exception as e:
            self.update_status(f"Error toggling 3D pointer: {e}")

    def update_3d_intensity(self):
        """Delegate 3D intensity update to Tab3D."""
        try:
            if hasattr(self, 'tab_3d') and self.tab_3d is not None:
                self.tab_3d.update_intensity()
        except Exception as e:
            self.update_status(f"Error updating 3D intensity: {e}")

    def change_slice_orientation(self, orientation):
        """Delegate slice orientation change to Tab3D."""
        try:
            if hasattr(self, 'tab_3d') and self.tab_3d is not None:
                self.tab_3d.change_slice_orientation(orientation)
        except Exception as e:
            self.update_status(f"Error changing slice orientation: {e}")

    def reset_3d_slice(self):
        """Delegate resetting 3D slice to Tab3D."""
        try:
            if hasattr(self, 'tab_3d') and self.tab_3d is not None:
                self.tab_3d.reset_slice()
        except Exception as e:
            self.update_status(f"Error resetting 3D slice: {e}")

    # === Tree & Context Menu Events ===
    def _ensure_current_file_from_item(self, item):
        """Ensure current_file_path is set by walking up the tree to the file root."""
        try:
            cur = item
            while cur is not None:
                item_type = cur.data(0, Qt.UserRole + 2)
                if item_type == "file_root":
                    file_path = cur.data(0, Qt.UserRole + 1)
                    if file_path:
                        self.current_file_path = file_path
                    break
                cur = cur.parent()
        except Exception as e:
            self.update_status(f"Error resolving current file: {e}")

    def on_tree_item_clicked(self, item, column):
        """
        Handle tree item single-click events - only show selection info.

        Args:
            item: QTreeWidgetItem that was clicked
            column: Column index (not used)
        """
        # Ensure we know which file this item belongs to
        self._ensure_current_file_from_item(item)
        # Get the full path stored in the item
        full_path = item.data(0, 32)  # Qt.UserRole = 32

        if full_path:
            # Update status to show selected item
            self.update_status(f"Selected: {full_path} (Double-click to load)")

            # Store selected dataset path
            self.selected_dataset_path = full_path

            # Update file info display with dataset details
            self.update_file_info_with_dataset(full_path)

            # Show dataset info in the workspace without loading
            self.show_dataset_info(item)
        else:
            # Root item or group without data
            item_text = item.text(0)
            self.update_status(f"Selected: {item_text}")

            # Show selection info for non-dataset items
            if hasattr(self, 'file_status_label'):
                self.file_status_label.setText(f"Selected: {item_text}")
            if hasattr(self, 'dataset_info_text'):
                self.dataset_info_text.setPlainText("Double-click on a dataset to load it into the workspace.")

    def on_tree_item_double_clicked(self, item, column):
        """
        Handle tree item double-click events - load dataset into workspace.

        Args:
            item: QTreeWidgetItem that was double-clicked
            column: Column index (not used)
        """
        # Get the full path stored in the item
        full_path = item.data(0, 32)  # Qt.UserRole = 32
        print(f"[DEBUG] Double-clicked item text: {item.text(0)}")
        print(f"[DEBUG] Double-clicked item full_path (Qt.UserRole=32): {full_path}")
        # Detect file root items to auto-open default dataset
        try:
            item_type = item.data(0, Qt.UserRole + 2)
        except Exception:
            item_type = None

        # If a dataset/group path exists, load it as before
        if full_path:
            # Update status to show loading
            self.update_status(f"Loading dataset: {full_path}")

            # Ensure current_file_path points to the owning file
            self._ensure_current_file_from_item(item)
            # Store selected dataset path
            self.selected_dataset_path = full_path
            print(f"[DEBUG] selected_dataset_path set: {self.selected_dataset_path}")

            # Load and visualize the dataset
            try:
                self.start_dataset_load()
                print("[DEBUG] visualize_selected_dataset call completed")
            except Exception as e:
                self.update_status(f"Error in double-click load: {e}")
                print(f"[DEBUG] Exception in double-click load: {e}")
        else:
            # If this is a file root, branch by file type
            if item_type == "file_root":
                # Ensure current_file_path points to this file
                self._ensure_current_file_from_item(item)
                fp = getattr(self, 'current_file_path', None)
                if fp and self._is_hdf5_path(fp):
                    print("[DEBUG] Double-clicked HDF5 file root; attempting to load default dataset '/entry/data/data'")
                    # Set the default dataset path
                    self.selected_dataset_path = '/entry/data/data'
                    # Verify the dataset exists; if not, show message
                    try:
                        with h5py.File(fp, 'r') as h5f:
                            exists = self.selected_dataset_path in h5f
                        print(f"[DEBUG] Default dataset exists? {exists}")
                        if not exists:
                            self.update_status("Default dataset '/entry/data/data' not found in file")
                            return
                    except Exception as e:
                        self.update_status(f"Error verifying default dataset: {e}")
                        return
                    # Visualize using existing logic (will use HDF5Loader for image data)
                    try:
                        self.visualize_selected_dataset()
                        print("[DEBUG] Default dataset visualization completed")
                    except Exception as e:
                        self.update_status(f"Error loading default dataset: {e}")
                elif fp and self._is_image_path(fp):
                    print("[DEBUG] Double-clicked image file root; loading image")
                    data = self._load_image_file(fp)
                    if data is None or int(getattr(data, 'size', 0)) == 0:
                        self.update_status("Failed to load image", level='error')
                        return
                    self.display_2d_data(data)
                    if hasattr(self, 'tabWidget_analysis'):
                        try:
                            self._select_2d_tab()
                        except Exception:
                            pass
                    # Update info text
                    try:
                        if hasattr(self, 'dataset_info_text'):
                            shp = tuple(map(int, getattr(data, 'shape', ())))
                            info = [f"Image file: {os.path.basename(fp)}",
                                    f"Shape: {shp}",
                                    f"Data Type: {getattr(data, 'dtype', '')}"]
                            self.dataset_info_text.setPlainText("\n".join(info))
                        if hasattr(self, 'file_status_label'):
                            self.file_status_label.setText(f"Image loaded: {os.path.basename(fp)}")
                    except Exception:
                        pass
                else:
                    # Unknown type: toggle expand/collapse
                    print("[DEBUG] Double-clicked unknown file root. Toggling expand/collapse.")
                    if item.isExpanded():
                        item.setExpanded(False)
                    else:
                        item.setExpanded(True)
            else:
                # Non-file root (group or child): toggle expand/collapse
                print("[DEBUG] Double-clicked a non-dataset (root/group/child). Toggling expand/collapse.")
                if item.isExpanded():
                    item.setExpanded(False)
                else:
                    item.setExpanded(True)

    def show_context_menu(self, position):
        """
        Show context menu for tree items.

        Args:
            position: Position where the context menu was requested
        """
        item = self.tree_data.itemAt(position)
        if not item:
            return

        # Check the item type
        item_type = item.data(0, Qt.UserRole + 2)

        if item_type == "file_root":
            # Create context menu for file root
            menu = QMenu(self)

            # Add collapse/expand options
            if item.isExpanded():
                collapse_action = QAction("Collapse", self)
                collapse_action.triggered.connect(lambda: self.collapse_item(item))
                menu.addAction(collapse_action)
            else:
                expand_action = QAction("Expand", self)
                expand_action.triggered.connect(lambda: self.expand_item(item))
                menu.addAction(expand_action)

            menu.addSeparator()

            remove_action = QAction("Remove File", self)
            remove_action.triggered.connect(lambda: self.remove_file(item))
            menu.addAction(remove_action)

            # Show menu at the requested position
            menu.exec_(self.tree_data.mapToGlobal(position))

        elif item_type == "folder_section":
            # Create context menu for folder section
            menu = QMenu(self)

            # Add collapse/expand options
            if item.isExpanded():
                collapse_action = QAction("Collapse Folder", self)
                collapse_action.triggered.connect(lambda: self.collapse_item(item))
                menu.addAction(collapse_action)
            else:
                expand_action = QAction("Expand Folder", self)
                expand_action.triggered.connect(lambda: self.expand_item(item))
                menu.addAction(expand_action)

            menu.addSeparator()

            # New: play images in this folder as a stacked sequence
            play_stack_action = QAction("Play images as stack", self)
            play_stack_action.setToolTip("Load all images in this folder as a frame stack and enable playback")
            play_stack_action.triggered.connect(lambda: self._play_folder_section_stack(item))
            menu.addAction(play_stack_action)

            menu.addSeparator()

            # Add option to collapse/expand all files in folder
            collapse_all_files_action = QAction("Collapse All Files", self)
            collapse_all_files_action.triggered.connect(lambda: self.collapse_all_files_in_folder(item))
            menu.addAction(collapse_all_files_action)

            expand_all_files_action = QAction("Expand All Files", self)
            expand_all_files_action.triggered.connect(lambda: self.expand_all_files_in_folder(item))
            menu.addAction(expand_all_files_action)

            menu.addSeparator()

            remove_folder_action = QAction("Remove Folder", self)
            remove_folder_action.triggered.connect(lambda: self.remove_folder_section(item))
            menu.addAction(remove_folder_action)

            # Show menu at the requested position
            menu.exec_(self.tree_data.mapToGlobal(position))

    def _play_folder_section_stack(self, item):
        """Stack all supported images within the folder section and play them in the 2D viewer.

        Supported formats: .tif, .tiff, .png, .jpg, .jpeg, .bmp
        Search is non-recursive (immediate files only) for the first iteration.
        """
        try:
            # Resolve folder path and name
            folder_path = item.data(0, Qt.UserRole + 1)
            if not folder_path or not os.path.isdir(folder_path):
                QMessageBox.information(self, "Play Images", "Selected folder path is invalid.")
                return
            folder_name = os.path.basename(folder_path)

            # Import on demand to avoid unnecessary startup overhead
            try:
                from dashpva.viewer.tools.file_convert import list_images, stack_images
            except Exception:
                QMessageBox.critical(self, "Play Images", "Required image utilities are unavailable.")
                return

            # Collect image files (non-recursive, lowercase patterns)
            patterns = ['*.tif', '*.tiff', '*.png', '*.jpg', '*.jpeg', '*.bmp']
            files = list_images(Path(folder_path), patterns, recursive=False)
            if not files:
                QMessageBox.information(self, "No Images", "No supported images found in the selected folder.")
                try:
                    self.update_status("No images found in folder", level='warning')
                except Exception:
                    pass
                return

            # Stack images; skip size mismatches internally
            vol, shape_hw, used = stack_images(files, log=lambda msg: self.update_status(str(msg)))
            if vol.size == 0:
                QMessageBox.information(self, "No Usable Images", "No images with a consistent shape could be loaded.")
                try:
                    self.update_status("No usable images (size mismatches)", level='warning')
                except Exception:
                    pass
                return

            # Safety: warn if very large memory footprint (>1 GB); proceed (no cancel) for initial iteration
            try:
                if getattr(vol, 'nbytes', 0) > 1_000_000_000:
                    sz_gb = vol.nbytes / (1024 * 1024 * 1024)
                    QMessageBox.warning(self, "Large Stack", f"Stack size is large: {sz_gb:.2f} GB. Playback may impact performance.")
                    self.update_status("Warning: Large stack loaded into memory")
            except Exception:
                pass

            # Display data in 2D viewer; enables frame controls and shows "Frame 0 of N"
            self.display_2d_data(vol)
            try:
                if hasattr(self, 'tabWidget_analysis') and self.tabWidget_analysis is not None:
                    self._select_2d_tab()
            except Exception:
                pass

            # Update UI labels
            try:
                if hasattr(self, 'file_status_label') and self.file_status_label is not None:
                    self.file_status_label.setText(f"Playing folder: {folder_name} ({int(vol.shape[0])} frames)")
            except Exception:
                pass
            try:
                if hasattr(self, 'dataset_info_text') and self.dataset_info_text is not None:
                    h, w = (int(shape_hw[0]), int(shape_hw[1])) if isinstance(shape_hw, tuple) and len(shape_hw) == 2 else (int(vol.shape[1]), int(vol.shape[2]))
                    info_lines = [
                        f"Folder path: {folder_path}",
                        f"Frame count: {int(vol.shape[0])}",
                        f"Frame shape (H,W): ({h}, {w})",
                        f"Dtype: {vol.dtype}",
                        f"Total elements: {int(vol.size):,}",
                    ]
                    self.dataset_info_text.setPlainText("\n".join(info_lines))
            except Exception:
                pass

            # Auto-start playback when multiple frames are available (default behavior)
            try:
                if int(vol.shape[0]) > 1:
                    self.start_playback()
            except Exception:
                pass

            # Status update
            try:
                self.update_status(f"Playing stack from folder: {folder_name} ({int(vol.shape[0])} frames)")
            except Exception:
                pass
        except Exception as e:
            QMessageBox.critical(self, "Play Images", f"Failed to stack images from folder: {e}")
            try:
                self.update_status(f"Error stacking images: {e}", level='error')
            except Exception:
                pass

    def remove_file(self, item):
        """
        Remove a file from the tree.

        Args:
            item: QTreeWidgetItem representing the file root to remove
        """
        item.data(0, Qt.UserRole + 1)
        file_name = item.text(0)

        # Confirm removal
        reply = QMessageBox.question(
            self,
            "Remove File",
            f"Are you sure you want to remove '{file_name}' from the tree?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # Remove the item from the tree
            root = self.tree_data.invisibleRootItem()
            root.removeChild(item)

            self.update_status(f"Removed file: {file_name}")

            # Update analysis placeholder if no files remain
            if self.tree_data.topLevelItemCount() == 0:
                if hasattr(self, 'label_analysis_placeholder'):
                    self.label_analysis_placeholder.setText("Load HDF5 data to begin analysis")

    def collapse_item(self, item):
        """
        Collapse a specific tree item.

        Args:
            item: QTreeWidgetItem to collapse
        """
        item.setExpanded(False)
        self.update_status(f"Collapsed: {item.text(0)}")

    def expand_item(self, item):
        """
        Expand a specific tree item.

        Args:
            item: QTreeWidgetItem to expand
        """
        item.setExpanded(True)
        self.update_status(f"Expanded: {item.text(0)}")

    def collapse_all(self):
        """Collapse all items in the tree."""
        if hasattr(self, 'tree_data'):
            self.tree_data.collapseAll()
            self.update_status("Collapsed all tree items")

    def expand_all(self):
        """Expand all items in the tree."""
        if hasattr(self, 'tree_data'):
            self.tree_data.expandAll()
            self.update_status("Expanded all tree items")

    def collapse_all_files_in_folder(self, folder_item):
        """
        Collapse all files within a folder section.

        Args:
            folder_item: QTreeWidgetItem representing the folder section
        """
        for i in range(folder_item.childCount()):
            child_item = folder_item.child(i)
            child_item.setExpanded(False)

        folder_name = folder_item.text(0)
        self.update_status(f"Collapsed all files in folder: {folder_name}")

    def expand_all_files_in_folder(self, folder_item):
        """
        Expand all files within a folder section.

        Args:
            folder_item: QTreeWidgetItem representing the folder section
        """
        for i in range(folder_item.childCount()):
            child_item = folder_item.child(i)
            child_item.setExpanded(True)

        folder_name = folder_item.text(0)
        self.update_status(f"Expanded all files in folder: {folder_name}")

    def remove_folder_section(self, folder_item):
        """
        Remove an entire folder section from the tree.

        Args:
            folder_item: QTreeWidgetItem representing the folder section to remove
        """
        folder_item.data(0, Qt.UserRole + 1)
        folder_name = folder_item.text(0)

        # Confirm removal
        reply = QMessageBox.question(
            self,
            "Remove Folder",
            f"Are you sure you want to remove the entire folder section '{folder_name}' from the tree?\n\nThis will remove all files in this folder from the tree.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # Remove the folder section from the tree
            root = self.tree_data.invisibleRootItem()
            root.removeChild(folder_item)

            self.update_status(f"Removed folder section: {folder_name}")

            # Update analysis placeholder if no files remain
            if self.tree_data.topLevelItemCount() == 0:
                if hasattr(self, 'file_status_label'):
                    self.file_status_label.setText("No HDF5 file loaded")
                if hasattr(self, 'dataset_info_text'):
                    self.dataset_info_text.setPlainText("Load HDF5 data to begin analysis")

    def show_dataset_info(self, item):
        """
        Show information about the selected dataset without loading it.

        Args:
            item: QTreeWidgetItem representing the dataset
        """
        try:
            full_path = item.data(0, 32)
            if not full_path or not self.current_file_path:
                return

            # Get dataset information
            with h5py.File(self.current_file_path, 'r') as h5file:
                if full_path in h5file:
                    dataset = h5file[full_path]

                    if isinstance(dataset, h5py.Dataset):
                        # Show dataset information
                        shape_str = f"{dataset.shape}" if dataset.shape else "scalar"
                        dtype_str = str(dataset.dtype)
                        size_str = f"{dataset.size:,}" if dataset.size > 0 else "0"

                        info_text = (f"Dataset: {full_path}\n"
                                   f"Shape: {shape_str}\n"
                                   f"Data Type: {dtype_str}\n"
                                   f"Size: {size_str} elements\n\n"
                                   f"Double-click to load into workspace")

                        # Update 2D display
                        if hasattr(self, 'dataset_info_text'):
                            self.dataset_info_text.setPlainText(info_text)
                    else:
                        # It's a group
                        group_info = f"Group: {full_path}\n\nContains {len(dataset)} items\n\nDouble-click to expand/collapse"
                        if hasattr(self, 'dataset_info_text'):
                            self.dataset_info_text.setPlainText(group_info)

        except Exception as e:
            error_msg = f"Error reading dataset info: {str(e)}"
            if hasattr(self, 'dataset_info_text'):
                self.dataset_info_text.setPlainText(error_msg)

    # === Frame Navigation ===
    @pyqtSlot()

    @pyqtSlot()

    @pyqtSlot(int)






    # === File Info Display ===
    def update_file_info_display(self, file_path, additional_info=None):
        """
        Update the file information display with details about the current file.

        Args:
            file_path (str): Path to the current file or status message
            additional_info (dict): Additional information to display
        """
        if not hasattr(self, 'file_info_text'):
            return

        try:
            if file_path == "No file loaded" or not os.path.exists(file_path):
                # Show default message
                self.file_info_text.setPlainText("Load an HDF5 file to view file information.")
                return

            # Get file information
            file_stats = os.stat(file_path)
            file_size = file_stats.st_size
            file_modified = os.path.getmtime(file_path)

            # Format file size
            if file_size < 1024:
                size_str = f"{file_size} bytes"
            elif file_size < 1024 * 1024:
                size_str = f"{file_size / 1024:.1f} KB"
            elif file_size < 1024 * 1024 * 1024:
                size_str = f"{file_size / (1024 * 1024):.1f} MB"
            else:
                size_str = f"{file_size / (1024 * 1024 * 1024):.1f} GB"

            # Format modification time
            import datetime
            mod_time = datetime.datetime.fromtimestamp(file_modified).strftime("%Y-%m-%d %H:%M:%S")

            # Get HDF5 file information
            info_lines = []
            info_lines.append(f"File: {os.path.basename(file_path)}")
            info_lines.append(f"Path: {os.path.dirname(file_path)}")
            info_lines.append(f"Size: {size_str}")
            info_lines.append(f"Modified: {mod_time}")

            # Show type-specific info
            try:
                if self._is_hdf5_path(file_path):
                    with h5py.File(file_path, 'r') as h5file:
                        # Count groups and datasets
                        def count_items(group, counts):
                            for key in group.keys():
                                item = group[key]
                                if isinstance(item, h5py.Group):
                                    counts['groups'] += 1
                                    count_items(item, counts)
                                elif isinstance(item, h5py.Dataset):
                                    counts['datasets'] += 1

                        counts = {'groups': 0, 'datasets': 0}
                        count_items(h5file, counts)

                        info_lines.append("")
                        info_lines.append("HDF5 Structure:")
                        info_lines.append(f"Groups: {counts['groups']}")
                        info_lines.append(f"Datasets: {counts['datasets']}")

                        # Get HDF5 attributes if any
                        if h5file.attrs:
                            info_lines.append(f"File Attributes: {len(h5file.attrs)}")
                elif self._is_image_path(file_path):
                    # Try to read image dimensions without forcing display
                    try:
                        import tifffile as tiff
                        data = tiff.imread(file_path)
                    except Exception:
                        data = None
                    if data is None:
                        try:
                            from PIL import Image
                            img = Image.open(file_path)
                            data = np.asarray(img)
                        except Exception:
                            data = None
                    if data is None:
                        try:
                            import imageio.v2 as iio
                            data = iio.imread(file_path)
                        except Exception:
                            data = None
                    if data is not None:
                        arr = np.asarray(data)
                        shp = tuple(map(int, getattr(arr, 'shape', ())))
                        info_lines.append("")
                        info_lines.append("Image Info:")
                        info_lines.append(f"Shape: {shp}")
                        info_lines.append(f"Data Type: {getattr(arr, 'dtype', '')}")
            except Exception:
                pass

            # Add additional info if provided
            if additional_info:
                info_lines.append("")
                info_lines.append("Selection Details:")
                for key, value in additional_info.items():
                    info_lines.append(f"{key}: {value}")

            # Update the file info tab
            self.file_info_text.setPlainText("\n".join(info_lines))

        except Exception as e:
            error_text = f"Error reading file information: {str(e)}"
            self.file_info_text.setPlainText(error_text)

    def update_file_info_with_dataset(self, dataset_path):
        """
        Update the file information display with details about the selected dataset.

        Args:
            dataset_path (str): Path to the selected dataset within the HDF5 file
        """
        if not self.current_file_path or not dataset_path:
            return

        try:
            with h5py.File(self.current_file_path, 'r') as h5file:
                if dataset_path in h5file:
                    item = h5file[dataset_path]

                    additional_info = {}

                    if isinstance(item, h5py.Dataset):
                        # Dataset information
                        additional_info['Selected Dataset'] = dataset_path
                        additional_info['Shape'] = str(item.shape) if item.shape else "scalar"
                        additional_info['Data Type'] = str(item.dtype)
                        additional_info['Size'] = f"{item.size:,} elements" if item.size > 0 else "0 elements"

                        # Memory size estimation
                        if item.size > 0:
                            mem_size = item.size * item.dtype.itemsize
                            if mem_size < 1024:
                                mem_str = f"{mem_size} bytes"
                            elif mem_size < 1024 * 1024:
                                mem_str = f"{mem_size / 1024:.1f} KB"
                            elif mem_size < 1024 * 1024 * 1024:
                                mem_str = f"{mem_size / (1024 * 1024):.1f} MB"
                            else:
                                mem_str = f"{mem_size / (1024 * 1024 * 1024):.1f} GB"
                            additional_info['Memory Size'] = mem_str

                        # Dataset attributes
                        if item.attrs:
                            additional_info['Dataset Attributes'] = f"{len(item.attrs)} attributes"

                        # Compression info
                        if item.compression:
                            additional_info['Compression'] = item.compression
                            if item.compression_opts:
                                additional_info['Compression Level'] = str(item.compression_opts)

                    elif isinstance(item, h5py.Group):
                        # Group information
                        additional_info['Selected Group'] = dataset_path
                        additional_info['Contains'] = f"{len(item)} items"

                        # Count subgroups and datasets
                        subgroups = sum(1 for key in item.keys() if isinstance(item[key], h5py.Group))
                        subdatasets = sum(1 for key in item.keys() if isinstance(item[key], h5py.Dataset))

                        if subgroups > 0:
                            additional_info['Subgroups'] = str(subgroups)
                        if subdatasets > 0:
                            additional_info['Subdatasets'] = str(subdatasets)

                        # Group attributes
                        if item.attrs:
                            additional_info['Group Attributes'] = f"{len(item.attrs)} attributes"

                    # Update the display with additional dataset/group info
                    self.update_file_info_display(self.current_file_path, additional_info)

        except Exception as e:
            # Fall back to basic file info if dataset reading fails
            self.update_file_info_display(self.current_file_path,
                                        {'Error': f"Could not read dataset info: {str(e)}"})

    # === Speckle Analysis & ROI ===













    # === Control Updates ===





    # === ROI Stats & Context Menu Actions ===

    def compute_roi_stats(self, frame_data, roi):
        try:
            if frame_data is None or roi is None:
                return None
            height, width = frame_data.shape
            pos = roi.pos()
            size = roi.size()
            x0 = max(0, int(pos.x()))
            y0 = max(0, int(pos.y()))
            w = max(1, int(size.x()))
            h = max(1, int(size.y()))
            x1 = min(width, x0 + w)
            y1 = min(height, y0 + h)
            if x0 >= x1 or y0 >= y1:
                return None
            sub = frame_data[y0:y1, x0:x1]
            stats = {
                'x': x0, 'y': y0, 'w': x1 - x0, 'h': y1 - y0,
                'sum': float(np.sum(sub)),
                'min': float(np.min(sub)),
                'max': float(np.max(sub)),
                'mean': float(np.mean(sub)),
                'std': float(np.std(sub)),
                'count': int(sub.size),
            }
            return stats
        except Exception:
            return None

    def show_roi_stats_for_roi(self, roi):
        """Delegate to ROIManager."""
        try:
            self.roi_manager.show_roi_stats_for_roi(roi)
        except Exception as e:
            self.update_status(f"Error showing ROI stats: {e}")

    def set_active_roi(self, roi):
        """Delegate to ROIManager."""
        try:
            self.roi_manager.set_active_roi(roi)
        except Exception as e:
            self.update_status(f"Error setting active ROI: {e}")

    def delete_roi(self, roi):
        """Delegate to ROIManager."""
        try:
            self.roi_manager.delete_roi(roi)
        except Exception as e:
            self.update_status(f"Error deleting ROI: {e}")

    # === File & Dataset Info Helpers ===

# === Entrypoint ===
def main():
    """Main entry point for the Workbench application."""
    app = QApplication(sys.argv)
    configure_app(app)

    # Set application properties
    app.setApplicationName("Workbench")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("DashPVA")

    # Initialize shared LogManager (installs global excepthook and rotating file handler)
    try:
        get_default_manager(app)
    except Exception:
        pass

    # Create and show the main window
    window = WorkbenchWindow()
    window.show()
    try:
        if hasattr(window, 'logger'):
            window.logger.info("Workbench started")
    except Exception:
        pass

    # Start the event loop
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
