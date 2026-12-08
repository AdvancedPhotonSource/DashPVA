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

from pathlib import Path

import pytest
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QApplication

import dashpva.settings as app_settings
from dashpva.viewer.core.base_window import BaseWindow
from dashpva.viewer.phase_fitter import PhaseFitApp
from dashpva.viewer.pyFAI_analysis import PyFAIAnalysisWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path))
    yield


def test_file_browser_viewers_inherit_base_window():
    assert issubclass(PhaseFitApp, BaseWindow)
    assert issubclass(PyFAIAnalysisWindow, BaseWindow)


def test_phase_fitter_path_inputs_are_persistable(qapp):
    window = PhaseFitApp()

    assert window.txt_poni.objectName() == "poniFile"
    assert window.txt_cif_dir.objectName() == "cifDirectory"
    assert window.txt_mask.objectName() == "maskFile"
    assert window.txt_substrate.objectName() == "substrateDirectory"
    visible_menus = [
        action.text() for action in window.menuBar().actions() if action.isVisible()
    ]
    assert visible_menus == ["Documentation", "File"]

    window.close()


def test_phase_fitter_cif_and_poni_paths_survive_restart(qapp, tmp_path):
    poni = str(Path(app_settings.DEFAULT_BROWSE_DIR) / "2022-3_calib.poni")
    window = PhaseFitApp()
    window.txt_cif_dir.setText(str(tmp_path))
    window.txt_poni.setText(poni)
    window.close()

    restored = PhaseFitApp()
    restored.restore_inputs()
    assert restored.txt_cif_dir.text() == str(tmp_path)
    assert restored.txt_poni.text() == poni
    restored.close()


def test_pyfai_poni_path_round_trips_and_reverts_bad_path(qapp):
    poni = str(Path(app_settings.DEFAULT_BROWSE_DIR) / "2022-3_calib.poni")
    window = PyFAIAnalysisWindow()
    window.poni_path.setText(poni)
    window.poni_path.editingFinished.emit()
    assert window.poni_file == poni
    window.close()

    restored = PyFAIAnalysisWindow()
    restored.restore_inputs()
    assert restored.poni_file == poni

    restored.poni_path.setText(poni + ".missing")
    restored.poni_path.editingFinished.emit()
    assert restored.poni_path.text() == poni
    restored.close()
