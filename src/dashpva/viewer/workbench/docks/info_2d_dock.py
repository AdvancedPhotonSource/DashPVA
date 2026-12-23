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

from typing import Optional

import h5py
import numpy as np
from typing import List, Optional, Sequence, Tuple
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel

from dashpva.utils.rsm_converter import RSMConverter
from dashpva.viewer.workbench.docks.information_dock_base import InformationDockBase


class Info2DDock(InformationDockBase):
    """Information dock specialized for 2D viewing state.

    Shows number of points in the current frame and X/Y axis variable labels.
    """

    def __init__(
        self,
        main_window=None,
        title: str = "2D Info",
        segment_name: Optional[str] = "2d",
        dock_area: Qt.DockWidgetArea = Qt.RightDockWidgetArea,
        show: bool = True,
        positions: list[dict] = [],
        frames_array: Tuple[List[np.ndarray], List[np.ndarray]] = []
    ):
        super().__init__(title=title, main_window=main_window, segment_name=segment_name, dock_area=dock_area, show=show)
        self.lbl_motor_positions = QLabel("—")
        self.lbl_motor_positions.setWordWrap(True)
        self.lbl_motor_positions.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_motor_positions.setToolTip(
            "Sample and detector motor positions for the displayed frame")
        self._widget.layout().insertRow(5, "Motor Positions:", self.lbl_motor_positions)

    def refresh(self) -> None:
        """Refresh the displayed information based on the main window's 2D state."""
        mw = getattr(self, 'main_window', None)
        if mw is None:
            return
        self._refresh_motor_positions(mw)
        # Try to keep mouse info consistent when refresh occurs
        try:
            xy = getattr(mw, '_last_hover_xy', None)
            frame = mw.get_current_frame_data() if hasattr(mw, 'get_current_frame_data') else None
            intensity = None
            H_val = K_val = L_val = None
            pos = None
            # Populate Mouse HKL even if no hover yet by falling back to center pixel
            if frame is not None and frame.ndim == 2:
                h, w = frame.shape
                # Validate hover position
                if xy is not None:
                    try:
                        x_hover, y_hover = int(xy[0]), int(xy[1])
                        if 0 <= x_hover < w and 0 <= y_hover < h:
                            x, y = x_hover, y_hover
                            pos = (x, y)
                        else:
                            x, y = w // 2, h // 2
                            pos = (x, y)
                    except Exception:
                        x, y = w // 2, h // 2
                        pos = (x, y)
                else:
                    x, y = w // 2, h // 2
                    pos = (x, y)
                # Intensity at chosen position
                try:
                    intensity = float(frame[y, x])
                except Exception:
                    intensity = None
                # HKL from cached q-grids if present
                try:
                    qxg = getattr(mw, '_qx_grid', None)
                    qyg = getattr(mw, '_qy_grid', None)
                    qzg = getattr(mw, '_qz_grid', None)
                    if qxg is not None and qyg is not None and qzg is not None:
                        if qxg.ndim == 3:
                            idx = int(mw.frame_spinbox.value()) if hasattr(mw, 'frame_spinbox') and mw.frame_spinbox.isEnabled() else 0
                            if 0 <= idx < qxg.shape[0]:
                                H_val = float(qxg[idx, y, x])
                            K_val = float(qyg[idx, y, x])
                            L_val = float(qzg[idx, y, x])
                        elif qxg.ndim == 2:
                            H_val = float(qxg[y, x])
                            K_val = float(qyg[y, x])
                            L_val = float(qzg[y, x])
                except Exception:
                    H_val = K_val = L_val = None
                # Update Mouse section in the dock
                self.set_mouse_info(pos, intensity, H_val, K_val, L_val)
        except Exception:
            pass
        # Points: show total points across data dimensions (include product, e.g., FxHxW = N)
        points_str = None
        low_val = None
        high_val = None
        try:
            data = getattr(mw, 'current_2d_data', None)
            if isinstance(data, np.ndarray):
                # total points
                total = int(data.size)
                points_str = f"{total:,}"
                # intensity low/high across dataset
                try:
                    low_val = float(np.min(data))
                except Exception:
                    low_val = None
                try:
                    high_val = float(np.max(data))
                except Exception:
                    high_val = None
        except Exception:
            points_str = None
        self.set_points(points_str)
        try:
            self.set_intensity(low_val, high_val)
        except Exception:
            pass
        # Axes: from WorkbenchWindow axis variables; annotate default source axes
        try:
            xlab = getattr(mw, 'axis_2d_x', None)
            ylab = getattr(mw, 'axis_2d_y', None)
            dx = xlab
            dy = ylab
            try:
                if isinstance(xlab, str) and xlab.strip().lower() in ("columns", "column"):
                    dx = f"{xlab}(Source)"
                if isinstance(ylab, str) and ylab.strip().lower() in ("row", "rows"):
                    dy = f"{ylab}(Source)"
            except Exception:
                pass
        except Exception:
            dx = None
            dy = None
        self.set_axes(dx, dy)
        
    def _define_metadata_arrays(self, main_window) -> None:
        file_path = getattr(main_window, 'current_file_path', None)
        data = getattr(main_window, 'current_2d_data', None)
        frame = 0
        try:
            with h5py.File(file_path, "r") as h5_file:
                self.positions = RSMConverter().get_motor_positions(h5_file, frame)
                self.frames_array = RSMConverter().get_circle_positions_batch(h5_file, 0, data.shape[0])
        except (OSError, KeyError, TypeError, ValueError):
            self.positions = []

    def _refresh_motor_positions(self, main_window) -> None:
        """Show the selected dataset's current-frame diffraction motors."""
        data = getattr(main_window, 'current_2d_data', None)
        frame = 0
        if getattr(data, 'ndim', 0) == 3:
            spinbox = getattr(main_window, 'frame_spinbox', None)
            frame = int(spinbox.value()) if spinbox is not None else 0
        file_path = getattr(main_window, 'current_file_path', None)
        selected = getattr(main_window, 'selected_dataset_path', None)
        if not file_path or not selected:
            self.lbl_motor_positions.setText("—")
            return
        groups = []
        for idx, role, heading in ((0, "sample", "Sample"), (1, "detector", "Detector")):
            filtered_positions = [p for p in self.positions if p["role"] == role]
            values = [
                f"  {position['name']}: {self.frames_array[idx][j][frame]:.6g} {position['units']}"
                    for j, position in enumerate(filtered_positions) 
             ]
            if values:
                groups.append("\n".join((f"{heading}:", *values)))
        self.lbl_motor_positions.setText("\n".join(groups) or "—")
