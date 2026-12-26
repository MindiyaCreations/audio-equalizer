"""
Main Window for Cascaded MFB Audio Filter Bode Plotter & Resistor/Potentiometer Tuner.
PyQt5 GUI featuring hardware controls, real-time plotting, component advisors,
potentiometer live-tuning hub, and interactive vector schematics.
"""

import sys
import os
import csv
import numpy as np

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox, QSlider,
    QPushButton, QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit,
    QProgressBar, QGroupBox, QFileDialog, QMessageBox, QFrame, QSplitter,
    QHeaderView
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QFont, QColor, QIcon

from e_series import (
    format_resistance, format_capacitance, parse_engineering_value,
    nearest_e96, nearest_e12_cap
)
from filter_model import (
    FILTER_PRESETS, design_hpf, design_lpf, compute_cascade_tf,
    find_bode_cutoffs, analyze_resistor_calibration, analyze_potentiometer_tuning
)
from audio_engine import (
    get_audio_devices, get_supported_sample_rates, MeasurementWorker,
    SD_AVAILABLE
)
from bode_widget import BodePlotWidget
from schematic_view import SchematicCanvas


DARK_STYLE = """
QMainWindow { background-color: #1e1e2e; color: #eceff4; font-family: 'Segoe UI', Arial; }
QWidget { background-color: #1e1e2e; color: #eceff4; }
QGroupBox {
    border: 1px solid #3b4252;
    border-radius: 6px;
    margin-top: 12px;
    font-weight: bold;
    color: #88c0d0;
    padding-top: 10px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
}
QLabel { color: #d8dee9; font-size: 11px; }
QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {
    background-color: #2e3440;
    border: 1px solid #434c5e;
    border-radius: 4px;
    padding: 4px 6px;
    color: #eceff4;
    font-size: 11px;
}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #88c0d0;
}
QComboBox::drop-down { border: none; }
QPushButton {
    background-color: #434c5e;
    color: #eceff4;
    border: 1px solid #4c566a;
    border-radius: 4px;
    padding: 6px 12px;
    font-weight: bold;
    font-size: 11px;
}
QPushButton:hover { background-color: #4c566a; }
QPushButton:pressed { background-color: #3b4252; }
QPushButton#btn_run {
    background-color: #2e7d32;
    border: 1px solid #388e3c;
    color: #ffffff;
    font-size: 12px;
    padding: 8px;
}
QPushButton#btn_run:hover { background-color: #388e3c; }
QPushButton#btn_live_tune {
    background-color: #434c5e;
    border: 1px solid #81a1c1;
    color: #88c0d0;
    font-size: 11px;
    padding: 8px;
    font-weight: bold;
}
QPushButton#btn_live_tune:checked {
    background-color: #bf616a;
    border: 1px solid #d08770;
    color: #ffffff;
}
QPushButton#btn_cal {
    background-color: #1565c0;
    border: 1px solid #1976d2;
    color: #ffffff;
}
QPushButton#btn_cal:hover { background-color: #1976d2; }
QPushButton#btn_clear_cal {
    background-color: #3b4252;
    border: 1px solid #4c566a;
    color: #eceff4;
}
QPushButton#btn_clear_cal:hover { background-color: #4c566a; }
QPushButton#btn_abort {
    background-color: #c62828;
    border: 1px solid #d32f2f;
    color: #ffffff;
}
QPushButton#btn_abort:hover { background-color: #d32f2f; }
QTabWidget::pane { border: 1px solid #3b4252; background: #1e1e2e; }
QTabBar::tab {
    background: #2e3440;
    color: #d8dee9;
    padding: 8px 16px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    font-weight: bold;
}
QTabBar::tab:selected { background: #3b4252; color: #88c0d0; border-bottom: 2px solid #88c0d0; }
QProgressBar {
    border: 1px solid #434c5e;
    border-radius: 4px;
    text-align: center;
    background-color: #2e3440;
    color: #eceff4;
    height: 16px;
    font-size: 10px;
}
QProgressBar::chunk { background-color: #88c0d0; border-radius: 3px; }
QTableWidget {
    background-color: #24273a;
    gridline-color: #3b4252;
    border: 1px solid #3b4252;
    border-radius: 4px;
    color: #eceff4;
}
QHeaderView::section {
    background-color: #2e3440;
    color: #88c0d0;
    padding: 5px;
    border: 1px solid #3b4252;
    font-weight: bold;
    font-size: 11px;
}
QTextEdit {
    background-color: #24273a;
    border: 1px solid #3b4252;
    border-radius: 4px;
    color: #eceff4;
    font-family: Consolas, monospace;
    font-size: 11px;
}
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MFB Audio Filter Bode Analyzer & Potentiometer/Resistor Tuner (0.1 Hz – 40 kHz)")
        self.resize(1360, 880)
        self.setStyleSheet(DARK_STYLE)

        self.cal_data = None
        self.worker = None

        self._build_ui()
        self._refresh_audio_devices()
        self._load_preset("CH2 (300 Hz - 1000 Hz)")
        self._update_target_bode()
        self._update_cal_ui_state()

    def _build_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # Left Column: Configuration & Controls (Width ~420px)
        left_pane = QWidget()
        left_layout = QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        left_pane.setMaximumWidth(440)

        # 1. Hardware & Audio Interface
        grp_hw = self._create_hardware_group()
        left_layout.addWidget(grp_hw)

        # 2. Filter Configuration & Target Cutoffs
        grp_filter = self._create_filter_group()
        left_layout.addWidget(grp_filter)

        # 3. Measurement Trigger & Progress
        grp_run = self._create_run_group()
        left_layout.addWidget(grp_run)

        left_layout.addStretch()

        # Right Column: Tabbed Views
        self.tabs = QTabWidget()
        self.tab_bode = QWidget()
        self.tab_pot = QWidget()
        self.tab_advice = QWidget()
        self.tab_schematic = QWidget()
        self.tab_export = QWidget()

        self._build_bode_tab()
        self._build_potentiometer_tab()
        self._build_advice_tab()
        self._build_schematic_tab()
        self._build_export_tab()

        self.tabs.addTab(self.tab_bode, "📈 Bode Plot & Live Measurement")
        self.tabs.addTab(self.tab_pot, "🎛️ Potentiometer Tuning Hub")
        self.tabs.addTab(self.tab_advice, "🔧 Resistor Calibration Advisor")
        self.tabs.addTab(self.tab_schematic, "📐 Circuit Schematic & Wiring")
        self.tabs.addTab(self.tab_export, "💾 Data Export & Measurement Log")

        # Splitter to allow user resizing between left controls and right plots
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_pane)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        main_layout.addWidget(splitter)

    # =========================================================================
    # LEFT PANEL GROUPS
    # =========================================================================

    def _create_hardware_group(self):
        grp = QGroupBox("🔊 USB Sound Card & Audio Interface")
        layout = QGridLayout(grp)
        layout.setSpacing(6)

        # Mode: Hardware vs Simulation
        self.cmb_sim_mode = QComboBox()
        self.cmb_sim_mode.addItems(["Physical USB Sound Card (Hardware)", "Simulation Mode (Virtual Circuit)"])
        self.cmb_sim_mode.currentIndexChanged.connect(self._on_sim_mode_changed)
        layout.addWidget(QLabel("Operation Mode:"), 0, 0)
        layout.addWidget(self.cmb_sim_mode, 0, 1, 1, 2)

        # Input & Output Device
        self.cmb_in_dev = QComboBox()
        self.cmb_out_dev = QComboBox()
        btn_refresh = QPushButton("🔄")
        btn_refresh.setToolTip("Refresh audio device list")
        btn_refresh.setFixedWidth(32)
        btn_refresh.clicked.connect(self._refresh_audio_devices)

        layout.addWidget(QLabel("Audio Input (Mic):"), 1, 0)
        layout.addWidget(self.cmb_in_dev, 1, 1)
        layout.addWidget(btn_refresh, 1, 2)

        layout.addWidget(QLabel("Audio Output (DAC):"), 2, 0)
        layout.addWidget(self.cmb_out_dev, 2, 1, 1, 2)

        # Sample Rate & Sweep Mode
        self.cmb_sr = QComboBox()
        self.cmb_sr.addItems(["48000 Hz", "96000 Hz", "192000 Hz", "44100 Hz"])
        self.cmb_sweep_mode = QComboBox()
        self.cmb_sweep_mode.addItems(["Chirp Sweep (Fast 2.5s)", "Stepped Sine (Precision)"])

        layout.addWidget(QLabel("Sample Rate:"), 3, 0)
        layout.addWidget(self.cmb_sr, 3, 1, 1, 2)

        layout.addWidget(QLabel("Stimulus Type:"), 4, 0)
        layout.addWidget(self.cmb_sweep_mode, 4, 1, 1, 2)

        # Frequency Range
        self.spn_f_start = QDoubleSpinBox()
        self.spn_f_start.setRange(0.1, 5000.0)
        self.spn_f_start.setDecimals(2)
        self.spn_f_start.setSingleStep(0.1)
        self.spn_f_start.setValue(0.1)
        self.spn_f_start.setSuffix(" Hz")

        self.spn_f_stop = QDoubleSpinBox()
        self.spn_f_stop.setRange(10.0, 40000.0)
        self.spn_f_stop.setValue(40000.0)
        self.spn_f_stop.setSuffix(" Hz")

        h_f = QHBoxLayout()
        h_f.addWidget(self.spn_f_start)
        h_f.addWidget(QLabel("to"))
        h_f.addWidget(self.spn_f_stop)
        layout.addWidget(QLabel("Sweep Range:"), 5, 0)
        layout.addLayout(h_f, 5, 1, 1, 2)

        # Amplitude Slider
        self.sld_amp = QSlider(Qt.Horizontal)
        self.sld_amp.setRange(5, 100)
        self.sld_amp.setValue(30)
        self.lbl_amp_val = QLabel("30% (0.30 V)")
        self.sld_amp.valueChanged.connect(
            lambda v: self.lbl_amp_val.setText(f"{v}% ({v/100:.2f} V)")
        )

        layout.addWidget(QLabel("Output Level:"), 6, 0)
        h_amp = QHBoxLayout()
        h_amp.addWidget(self.sld_amp)
        h_amp.addWidget(self.lbl_amp_val)
        layout.addLayout(h_amp, 6, 1, 1, 2)

        # Number of Sweep Data Points (Logarithmically Distributed)
        self.spn_num_points = QSpinBox()
        self.spn_num_points.setRange(10, 1000)
        self.spn_num_points.setValue(60)
        self.spn_num_points.setSingleStep(10)
        self.spn_num_points.setSuffix(" pts (log)")
        self.spn_num_points.setToolTip("Set number of logarithmic frequency test points across the 10 Hz – 30 kHz range (10 - 1000)")
        layout.addWidget(QLabel("Data Points:"), 7, 0)
        layout.addWidget(self.spn_num_points, 7, 1, 1, 2)

        return grp

    def _create_filter_group(self):
        grp = QGroupBox("🎛️ Filter Configuration & Target Cutoffs")
        layout = QGridLayout(grp)
        layout.setSpacing(5)

        # Channel Preset Selector
        self.cmb_preset = QComboBox()
        self.cmb_preset.addItems(list(FILTER_PRESETS.keys()) + ["Custom Band (0.1 Hz – 40 kHz)"])
        self.cmb_preset.currentTextChanged.connect(self._on_preset_selected)
        layout.addWidget(QLabel("Filter Band:"), 0, 0)
        layout.addWidget(self.cmb_preset, 0, 1, 1, 2)

        # Target Cutoffs
        self.spn_target_hp = QDoubleSpinBox()
        self.spn_target_hp.setRange(0.1, 20000.0)
        self.spn_target_hp.setDecimals(2)
        self.spn_target_hp.setSingleStep(0.1)
        self.spn_target_hp.setValue(300.0)
        self.spn_target_hp.setSuffix(" Hz")
        self.spn_target_hp.valueChanged.connect(self._update_target_bode)

        self.spn_target_lp = QDoubleSpinBox()
        self.spn_target_lp.setRange(10.0, 40000.0)
        self.spn_target_lp.setValue(1000.0)
        self.spn_target_lp.setSuffix(" Hz")
        self.spn_target_lp.valueChanged.connect(self._update_target_bode)

        layout.addWidget(QLabel("Target HP Cutoff:"), 1, 0)
        layout.addWidget(self.spn_target_hp, 1, 1, 1, 2)
        layout.addWidget(QLabel("Target LP Cutoff:"), 2, 0)
        layout.addWidget(self.spn_target_lp, 2, 1, 1, 2)

        # HPF Components
        lbl_hpf_head = QLabel("HPF Stage Components (3x Cap C, R1 Shunt, R2 Fbk):")
        lbl_hpf_head.setStyleSheet("color: #88c0d0; font-weight: bold;")
        layout.addWidget(lbl_hpf_head, 3, 0, 1, 3)

        self.txt_c_hp = QLineEdit("12n")
        self.txt_r1_hp = QLineEdit("21k")
        self.txt_r2_hp = QLineEdit("93.1k")

        h_hpf = QHBoxLayout()
        h_hpf.addWidget(QLabel("C:"))
        h_hpf.addWidget(self.txt_c_hp)
        h_hpf.addWidget(QLabel("R1:"))
        h_hpf.addWidget(self.txt_r1_hp)
        h_hpf.addWidget(QLabel("R2:"))
        h_hpf.addWidget(self.txt_r2_hp)
        layout.addLayout(h_hpf, 4, 0, 1, 3)

        # LPF Components
        lbl_lpf_head = QLabel("LPF Stage Components (C1 Shunt, C2 Fbk, R1, R2, R3):")
        lbl_lpf_head.setStyleSheet("color: #a3be8c; font-weight: bold;")
        layout.addWidget(lbl_lpf_head, 5, 0, 1, 3)

        self.txt_c1_lp = QLineEdit("12n")
        self.txt_c2_lp = QLineEdit("1.2n")
        self.txt_r1_lp = QLineEdit("21k")
        self.txt_r2_lp = QLineEdit("82.5k")
        self.txt_r3_lp = QLineEdit("21k")

        h_lpf1 = QHBoxLayout()
        h_lpf1.addWidget(QLabel("C1:"))
        h_lpf1.addWidget(self.txt_c1_lp)
        h_lpf1.addWidget(QLabel("C2:"))
        h_lpf1.addWidget(self.txt_c2_lp)
        h_lpf1.addWidget(QLabel("R2(Ser):"))
        h_lpf1.addWidget(self.txt_r2_lp)
        layout.addLayout(h_lpf1, 6, 0, 1, 3)

        h_lpf2 = QHBoxLayout()
        h_lpf2.addWidget(QLabel("R1 (In):"))
        h_lpf2.addWidget(self.txt_r1_lp)
        h_lpf2.addWidget(QLabel("R3 (Fbk):"))
        h_lpf2.addWidget(self.txt_r3_lp)
        layout.addLayout(h_lpf2, 7, 0, 1, 3)

        # Button to re-calculate ideal resistors
        btn_calc_ideal = QPushButton("💡 Auto-Calculate Standard Resistors")
        btn_calc_ideal.clicked.connect(self._auto_calculate_ideal_resistors)
        layout.addWidget(btn_calc_ideal, 8, 0, 1, 3)

        return grp

    def _create_run_group(self):
        grp = QGroupBox("🚀 Measurement Execution")
        layout = QVBoxLayout(grp)
        layout.setSpacing(6)

        # Row 1: Primary Sweep & Abort
        h_row1 = QHBoxLayout()
        self.btn_run = QPushButton("▶ Run Single Sweep")
        self.btn_run.setObjectName("btn_run")
        self.btn_run.clicked.connect(lambda: self._start_measurement(continuous=False))

        self.btn_abort = QPushButton("⏹ Abort")
        self.btn_abort.setObjectName("btn_abort")
        self.btn_abort.setEnabled(False)
        self.btn_abort.clicked.connect(self._abort_measurement)

        h_row1.addWidget(self.btn_run, stretch=2)
        h_row1.addWidget(self.btn_abort, stretch=1)
        layout.addLayout(h_row1)

        # Row 2: Loopback Cal & Clear Cal Baseline
        h_row2 = QHBoxLayout()
        self.btn_cal = QPushButton("🔄 Loopback Cal")
        self.btn_cal.setObjectName("btn_cal")
        self.btn_cal.setToolTip("Calibrate sound card with direct DAC-to-ADC loopback cable")
        self.btn_cal.clicked.connect(self._start_loopback_cal)

        self.btn_clear_cal = QPushButton("Reset / Clear Cal")
        self.btn_clear_cal.setObjectName("btn_clear_cal")
        self.btn_clear_cal.setToolTip("Clear stored loopback calibration baseline and return to Raw (Uncalibrated) mode")
        self.btn_clear_cal.clicked.connect(self._clear_loopback_cal)

        h_row2.addWidget(self.btn_cal, stretch=1)
        h_row2.addWidget(self.btn_clear_cal, stretch=1)
        layout.addLayout(h_row2)

        # Live Continuous Tuning Button (For screwdriver adjustment on potentiometers!)
        self.btn_live_tune = QPushButton("🔄 Live Continuous Tuning (Potentiometer Mode)")
        self.btn_live_tune.setObjectName("btn_live_tune")
        self.btn_live_tune.setCheckable(True)
        self.btn_live_tune.clicked.connect(self._toggle_live_tuning)
        layout.addWidget(self.btn_live_tune)

        # Progress Bar & Status
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.lbl_status = QLabel("Ready. Select USB sound card and click 'Run Single Sweep' or 'Live Continuous Tuning'.")
        self.lbl_status.setStyleSheet("color: #88c0d0; font-size: 11px;")
        layout.addWidget(self.lbl_status)

        # Level VU Bar
        h_vu = QHBoxLayout()
        h_vu.addWidget(QLabel("Input Level:"))
        self.bar_vu = QProgressBar()
        self.bar_vu.setRange(-60, 0)
        self.bar_vu.setValue(-60)
        self.bar_vu.setTextVisible(True)
        self.bar_vu.setFormat("%v dBFS")
        self.bar_vu.setFixedHeight(14)
        h_vu.addWidget(self.bar_vu)
        layout.addLayout(h_vu)

        return grp

    # =========================================================================
    # TAB 1: BODE PLOT
    # =========================================================================

    def _build_bode_tab(self):
        layout = QVBoxLayout(self.tab_bode)
        layout.setContentsMargins(6, 6, 6, 6)

        # Top summary banner
        self.lbl_bode_summary = QLabel(
            "Target Range: 300.0 Hz – 1000.0 Hz | Measured: [Awaiting Sweep] | Calibration: None"
        )
        self.lbl_bode_summary.setStyleSheet(
            "background-color: #2e3440; padding: 6px; border-radius: 4px; font-weight: bold; color: #eceff4;"
        )
        layout.addWidget(self.lbl_bode_summary)

        # Bode Canvas
        self.bode_canvas = BodePlotWidget(self)
        layout.addWidget(self.bode_canvas)

    # =========================================================================
    # TAB 2: POTENTIOMETER TUNING HUB
    # =========================================================================

    def _build_potentiometer_tab(self):
        layout = QVBoxLayout(self.tab_pot)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        lbl_head = QLabel("🎛️ Real-Time Potentiometer / Trimpot Calibration Hub")
        lbl_head.setStyleSheet("font-size: 14px; font-weight: bold; color: #88c0d0;")
        layout.addWidget(lbl_head)

        lbl_desc = QLabel(
            "Live guidance for calibrating your filter with potentiometers/trimpots using a screwdriver. "
            "Click 'Live Continuous Tuning' on the left to watch cutoff markers track in real time!"
        )
        lbl_desc.setStyleSheet("color: #d8dee9; font-size: 11px;")
        layout.addWidget(lbl_desc)

        # Two Cards for HPF Pot and LPF Pot
        h_gauges = QHBoxLayout()
        h_gauges.setSpacing(12)

        # HPF Potentiometer Card
        self.grp_hpf_pot = QGroupBox("🔵 HPF Trimpot: Ground Shunt (R_HP1)")
        layout_hpf_pot = QVBoxLayout(self.grp_hpf_pot)
        layout_hpf_pot.setSpacing(6)
        self.lbl_hpf_pot_status = QLabel("Target: 300.0 Hz | Live: --- Hz\nStatus: Awaiting Sweep")
        self.lbl_hpf_pot_status.setStyleSheet("font-size: 12px; font-weight: bold; color: #88c0d0; padding: 4px;")
        self.lbl_hpf_pot_action = QLabel("Action: Start sweep or live tuning loop.")
        self.lbl_hpf_pot_action.setStyleSheet("font-size: 12px; color: #eceff4; background: #24273a; padding: 8px; border-radius: 4px;")
        self.lbl_hpf_pot_target_r = QLabel("Target Pot Resistance: --- kΩ")
        self.lbl_hpf_pot_target_r.setStyleSheet("font-size: 13px; font-weight: bold; color: #ebcb8b;")
        layout_hpf_pot.addWidget(self.lbl_hpf_pot_status)
        layout_hpf_pot.addWidget(self.lbl_hpf_pot_action)
        layout_hpf_pot.addWidget(self.lbl_hpf_pot_target_r)
        h_gauges.addWidget(self.grp_hpf_pot)

        # LPF Potentiometer Card
        self.grp_lpf_pot = QGroupBox("🟢 LPF Trimpot: Inverting Series (R_LP2)")
        layout_lpf_pot = QVBoxLayout(self.grp_lpf_pot)
        layout_lpf_pot.setSpacing(6)
        self.lbl_lpf_pot_status = QLabel("Target: 1000.0 Hz | Live: --- Hz\nStatus: Awaiting Sweep")
        self.lbl_lpf_pot_status.setStyleSheet("font-size: 12px; font-weight: bold; color: #a3be8c; padding: 4px;")
        self.lbl_lpf_pot_action = QLabel("Action: Start sweep or live tuning loop.")
        self.lbl_lpf_pot_action.setStyleSheet("font-size: 12px; color: #eceff4; background: #24273a; padding: 8px; border-radius: 4px;")
        self.lbl_lpf_pot_target_r = QLabel("Target Pot Resistance: --- kΩ")
        self.lbl_lpf_pot_target_r.setStyleSheet("font-size: 13px; font-weight: bold; color: #ebcb8b;")
        layout_lpf_pot.addWidget(self.lbl_lpf_pot_status)
        layout_lpf_pot.addWidget(self.lbl_lpf_pot_action)
        layout_lpf_pot.addWidget(self.lbl_lpf_pot_target_r)
        h_gauges.addWidget(self.grp_lpf_pot)

        layout.addLayout(h_gauges)

        # Hardware Configuration
        grp_settings = QGroupBox("⚙️ Potentiometer Hardware Configuration")
        grid_settings = QGridLayout(grp_settings)
        grid_settings.addWidget(QLabel("HPF Trimpot:"), 0, 0)
        self.cmb_hp_pot_choice = QComboBox()
        self.cmb_hp_pot_choice.addItems(["R_HP1 (Ground Shunt - Recommended)", "R_HP2 (OpAmp Feedback)"])
        grid_settings.addWidget(self.cmb_hp_pot_choice, 0, 1)

        grid_settings.addWidget(QLabel("LPF Trimpot:"), 0, 2)
        self.cmb_lp_pot_choice = QComboBox()
        self.cmb_lp_pot_choice.addItems(["R_LP2 (Inverting Series - Zero Gain Shift)", "R_LP3 (Feedback)"])
        grid_settings.addWidget(self.cmb_lp_pot_choice, 0, 3)

        grid_settings.addWidget(QLabel("Trimpot Package:"), 1, 0)
        self.cmb_pot_type = QComboBox()
        self.cmb_pot_type.addItems(["25-Turn Cermet Trimmer (3296W)", "10-Turn Precision Pot", "Single-Turn (270° Trimpot)"])
        grid_settings.addWidget(self.cmb_pot_type, 1, 1)

        grid_settings.addWidget(QLabel("Nominal Pot Value:"), 1, 2)
        self.cmb_pot_nominal = QComboBox()
        self.cmb_pot_nominal.addItems(["50 kΩ", "100 kΩ", "20 kΩ", "10 kΩ", "200 kΩ", "500 kΩ"])
        grid_settings.addWidget(self.cmb_pot_nominal, 1, 3)
        layout.addWidget(grp_settings)

        # Virtual Trimpot Knobs for Simulation Mode
        self.grp_sim_knobs = QGroupBox("🧪 Virtual Potentiometer Knobs (Simulation Practice)")
        layout_sim = QGridLayout(self.grp_sim_knobs)
        layout_sim.addWidget(QLabel("HPF Trimpot (R_HP1):"), 0, 0)
        self.sld_sim_hp = QSlider(Qt.Horizontal)
        self.sld_sim_hp.setRange(50, 150)
        self.sld_sim_hp.setValue(100)
        self.lbl_sim_hp_val = QLabel("100% (Nominal)")
        self.sld_sim_hp.valueChanged.connect(self._on_sim_pot_slider_changed)
        layout_sim.addWidget(self.sld_sim_hp, 0, 1)
        layout_sim.addWidget(self.lbl_sim_hp_val, 0, 2)

        layout_sim.addWidget(QLabel("LPF Trimpot (R_LP2):"), 1, 0)
        self.sld_sim_lp = QSlider(Qt.Horizontal)
        self.sld_sim_lp.setRange(50, 150)
        self.sld_sim_lp.setValue(100)
        self.lbl_sim_lp_val = QLabel("100% (Nominal)")
        self.sld_sim_lp.valueChanged.connect(self._on_sim_pot_slider_changed)
        layout_sim.addWidget(self.sld_sim_lp, 1, 1)
        layout_sim.addWidget(self.lbl_sim_lp_val, 1, 2)
        layout.addWidget(self.grp_sim_knobs)

        # DMM Resistance Setup Guide
        layout.addWidget(QLabel("📋 Digital Multimeter (DMM) Dial-In Instructions:"))
        self.txt_pot_instructions = QTextEdit()
        self.txt_pot_instructions.setReadOnly(True)
        self.txt_pot_instructions.setMaximumHeight(140)
        self.txt_pot_instructions.setPlaceholderText(
            "Instructions on where to place DMM probes to dial in resistance values directly..."
        )
        layout.addWidget(self.txt_pot_instructions)

    # =========================================================================
    # TAB 3: RESISTOR ADVISOR
    # =========================================================================

    def _build_advice_tab(self):
        layout = QVBoxLayout(self.tab_advice)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Header cards
        h_cards = QHBoxLayout()
        self.lbl_card_hp = QLabel("HPF Cutoff:\nTarget: 300 Hz | Meas: ---\nError: ---")
        self.lbl_card_hp.setStyleSheet(
            "background-color: #2e3440; border-left: 4px solid #88c0d0; padding: 8px; border-radius: 4px;"
        )
        self.lbl_card_lp = QLabel("LPF Cutoff:\nTarget: 1000 Hz | Meas: ---\nError: ---")
        self.lbl_card_lp.setStyleSheet(
            "background-color: #2e3440; border-left: 4px solid #a3be8c; padding: 8px; border-radius: 4px;"
        )
        self.lbl_card_gain = QLabel("Filter Performance:\nPeak Gain: --- dB\nBandwidth: --- Hz")
        self.lbl_card_gain.setStyleSheet(
            "background-color: #2e3440; border-left: 4px solid #ebcb8b; padding: 8px; border-radius: 4px;"
        )
        h_cards.addWidget(self.lbl_card_hp)
        h_cards.addWidget(self.lbl_card_lp)
        h_cards.addWidget(self.lbl_card_gain)
        layout.addLayout(h_cards)

        # Resistor Guidance Table
        lbl_tbl = QLabel("📋 Exact Resistor Modification & Tuning Guidance:")
        lbl_tbl.setStyleSheet("font-weight: bold; color: #88c0d0; font-size: 12px;")
        layout.addWidget(lbl_tbl)

        self.table_resistors = QTableWidget(5, 7)
        headers = [
            "Resistor", "Stage / Role", "Current Value", "Ideal Target",
            "Nearest E96 (1%)", "Parallel Trim (No Desolder)", "Series Trim"
        ]
        self.table_resistors.setHorizontalHeaderLabels(headers)
        self.table_resistors.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_resistors.verticalHeader().setVisible(False)
        self.table_resistors.setMinimumHeight(180)
        layout.addWidget(self.table_resistors)

        # Step-by-Step Instructions Text Box
        lbl_inst = QLabel("🛠️ Workbench Calibration Step-by-Step Instructions:")
        lbl_inst.setStyleSheet("font-weight: bold; color: #a3be8c; font-size: 12px;")
        layout.addWidget(lbl_inst)

        self.txt_instructions = QTextEdit()
        self.txt_instructions.setReadOnly(True)
        self.txt_instructions.setPlaceholderText(
            "Run a Bode measurement to receive customized step-by-step instructions on tuning resistors..."
        )
        layout.addWidget(self.txt_instructions)

    # =========================================================================
    # TAB 4: SCHEMATIC
    # =========================================================================

    def _build_schematic_tab(self):
        layout = QVBoxLayout(self.tab_schematic)
        layout.setContentsMargins(8, 8, 8, 8)

        # Interactive Vector Schematic Canvas
        self.schematic_canvas = SchematicCanvas(self)
        layout.addWidget(self.schematic_canvas)

        # Hardware connection notes
        txt_wiring = QTextEdit()
        txt_wiring.setReadOnly(True)
        txt_wiring.setMaximumHeight(160)
        txt_wiring.setHtml("""
        <h4 style="color:#88c0d0; margin-bottom:4px;">🔌 Sound Card Test Connections:</h4>
        <ul style="color:#eceff4; font-size:11px; margin-top:2px;">
            <li><b>Signal Output (DAC):</b> Connect the <b>Green 3.5mm plug Tip</b> to the filter input (before Stage 1 HPF C1).</li>
            <li><b>Response Input (ADC):</b> Connect the <b>Pink 3.5mm plug Tip (Mic/Line In)</b> to the filter output (after Stage 2 LPF OpAmp).</li>
            <li><b>Common Ground:</b> Connect the <b>Sleeve</b> of both 3.5mm jacks to the breadboard/PCB <b>GND (0V)</b> rail.</li>
            <li><b>Level Matching:</b> USB sound card mic inputs are sensitive. Keep output volume at <b>15% - 30%</b> to prevent op-amp clipping.</li>
            <li><b>Loopback Calibration:</b> To remove sound card frequency response quirks, connect DAC Out directly to Mic In with a 3.5mm patch cable and press <b>'Loopback Cal'</b>.</li>
        </ul>
        """)
        layout.addWidget(txt_wiring)

    # =========================================================================
    # TAB 5: EXPORT & REPORTS
    # =========================================================================

    def _build_export_tab(self):
        layout = QVBoxLayout(self.tab_export)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        layout.addWidget(QLabel("💾 Save & Export Measurement Data:"))

        h_btns = QHBoxLayout()
        btn_csv = QPushButton("📄 Export Bode Data to CSV")
        btn_csv.clicked.connect(self._export_csv)
        btn_img = QPushButton("🖼️ Save Plot Image (PNG/PDF)")
        btn_img.clicked.connect(self._export_plot_image)
        btn_rpt = QPushButton("📝 Save Calibration Report (TXT)")
        btn_rpt.clicked.connect(self._export_report)
        btn_copy = QPushButton("📋 Copy Log to Clipboard")
        btn_copy.clicked.connect(self._copy_log_to_clipboard)
        h_btns.addWidget(btn_csv)
        h_btns.addWidget(btn_img)
        h_btns.addWidget(btn_rpt)
        h_btns.addWidget(btn_copy)
        layout.addLayout(h_btns)

        layout.addWidget(QLabel("Full Measurement Log & Resistor Tuning Summary:"))
        self.txt_export_preview = QTextEdit()
        self.txt_export_preview.setReadOnly(True)
        self.txt_export_preview.setStyleSheet(
            "background-color: #24273a; color: #eceff4; font-family: 'Consolas', 'Courier New', monospace; font-size: 11px; padding: 6px;"
        )
        layout.addWidget(self.txt_export_preview)

    # =========================================================================
    # EVENT HANDLERS & LOGIC
    # =========================================================================

    def _on_sim_mode_changed(self, idx):
        is_sim = (idx == 1)
        self.cmb_in_dev.setEnabled(not is_sim)
        self.cmb_out_dev.setEnabled(not is_sim)
        self.grp_sim_knobs.setVisible(is_sim)
        if is_sim:
            self.lbl_status.setText("Simulation Mode active. Circuit response will be computed numerically.")
        else:
            self.lbl_status.setText("Hardware Mode active. Audio will stream via USB sound card.")

    def _refresh_audio_devices(self):
        self.cmb_in_dev.clear()
        self.cmb_out_dev.clear()

        dev_info = get_audio_devices()
        in_list = dev_info["inputs"]
        out_list = dev_info["outputs"]

        for d in in_list:
            prefix = "[USB] " if d["is_usb"] else ""
            api = f" [{d['api']}]" if d.get("api") else ""
            self.cmb_in_dev.addItem(f"{prefix}{d['name']}{api} (ID {d['index']})", d["index"])

        for d in out_list:
            prefix = "[USB] " if d["is_usb"] else ""
            api = f" [{d['api']}]" if d.get("api") else ""
            self.cmb_out_dev.addItem(f"{prefix}{d['name']}{api} (ID {d['index']})", d["index"])

        if dev_info["default_in"] is not None:
            for idx in range(self.cmb_in_dev.count()):
                if self.cmb_in_dev.itemData(idx) == dev_info["default_in"]:
                    self.cmb_in_dev.setCurrentIndex(idx)
                    break

        if dev_info["default_out"] is not None:
            for idx in range(self.cmb_out_dev.count()):
                if self.cmb_out_dev.itemData(idx) == dev_info["default_out"]:
                    self.cmb_out_dev.setCurrentIndex(idx)
                    break

    def _load_preset(self, preset_name):
        if preset_name in FILTER_PRESETS:
            p = FILTER_PRESETS[preset_name]
            self.spn_target_hp.setValue(p["fc_hp"])
            self.spn_target_lp.setValue(p["fc_lp"])

            h = p["hpf"]
            self.txt_c_hp.setText(format_capacitance(h["c_hp"]))
            self.txt_r1_hp.setText(format_resistance(h["r1"]))
            self.txt_r2_hp.setText(format_resistance(h["r2"]))

            l = p["lpf"]
            self.txt_c1_lp.setText(format_capacitance(l["c1"]))
            self.txt_c2_lp.setText(format_capacitance(l["c2"]))
            self.txt_r1_lp.setText(format_resistance(l["r1"]))
            self.txt_r2_lp.setText(format_resistance(l["r2"]))
            self.txt_r3_lp.setText(format_resistance(l["r3"]))

    def _on_preset_selected(self, text):
        if text in FILTER_PRESETS:
            self._load_preset(text)
            self._update_target_bode()

    def _get_current_components(self):
        c_hp = parse_engineering_value(self.txt_c_hp.text()) or 12e-9
        r1_hp = parse_engineering_value(self.txt_r1_hp.text()) or 21e3
        r2_hp = parse_engineering_value(self.txt_r2_hp.text()) or 93.1e3

        c1_lp = parse_engineering_value(self.txt_c1_lp.text()) or 12e-9
        c2_lp = parse_engineering_value(self.txt_c2_lp.text()) or 1.2e-9
        r1_lp = parse_engineering_value(self.txt_r1_lp.text()) or 21e3
        r2_lp = parse_engineering_value(self.txt_r2_lp.text()) or 82.5e3
        r3_lp = parse_engineering_value(self.txt_r3_lp.text()) or 21e3

        return {
            "hpf": {"c_hp": c_hp, "r1": r1_hp, "r2": r2_hp},
            "lpf": {"c1": c1_lp, "c2": c2_lp, "r1": r1_lp, "r2": r2_lp, "r3": r3_lp}
        }

    def _auto_calculate_ideal_resistors(self):
        f_hp = self.spn_target_hp.value()
        f_lp = self.spn_target_lp.value()
        if f_hp >= f_lp:
            QMessageBox.warning(self, "Invalid Cutoffs", "HP Cutoff must be less than LP Cutoff.")
            return

        c_hp = parse_engineering_value(self.txt_c_hp.text())
        c2_lp = parse_engineering_value(self.txt_c2_lp.text())

        res_hp = design_hpf(f_hp, preferred_c=c_hp)
        res_lp = design_lpf(f_lp, preferred_c2=c2_lp)

        self.txt_c_hp.setText(format_capacitance(res_hp["c_std"]))
        self.txt_r1_hp.setText(format_resistance(res_hp["r1_std"]))
        self.txt_r2_hp.setText(format_resistance(res_hp["r2_std"]))

        self.txt_c1_lp.setText(format_capacitance(res_lp["c1_std"]))
        self.txt_c2_lp.setText(format_capacitance(res_lp["c2_std"]))
        self.txt_r1_lp.setText(format_resistance(res_lp["r1_std"]))
        self.txt_r2_lp.setText(format_resistance(res_lp["r2_std"]))
        self.txt_r3_lp.setText(format_resistance(res_lp["r3_std"]))

        self._update_target_bode()
        self.lbl_status.setText(
            f"Calculated standard E96 resistors for {f_hp:.1f} Hz – {f_lp:.1f} Hz."
        )

    def _update_target_bode(self):
        comps = self._get_current_components()
        f_start = self.spn_f_start.value()
        f_stop = self.spn_f_stop.value()

        freqs = np.logspace(np.log10(f_start), np.log10(f_stop), 400)
        _, mag_db, phase_deg = compute_cascade_tf(freqs, comps["hpf"], comps["lpf"])

        cutoffs = {
            "fc_hp": self.spn_target_hp.value(),
            "fc_lp": self.spn_target_lp.value()
        }

        self.bode_canvas.set_target_response(freqs, mag_db, phase_deg, cutoffs)
        self.schematic_canvas.update_components(comps["hpf"], comps["lpf"])

    def _on_sim_pot_slider_changed(self):
        val_hp = self.sld_sim_hp.value() / 100.0
        val_lp = self.sld_sim_lp.value() / 100.0

        self.lbl_sim_hp_val.setText(f"{self.sld_sim_hp.value()}% ({val_hp:+.2f}x)")
        self.lbl_sim_lp_val.setText(f"{self.sld_sim_lp.value()}% ({val_lp:+.2f}x)")

        if self.cmb_sim_mode.currentIndex() == 1:
            comps = self._get_current_components()
            comps["hpf"]["r1"] *= val_hp
            comps["lpf"]["r2"] *= val_lp

            if self.worker and self.worker.isRunning():
                self.worker.sim_filter_params = comps
            else:
                f_start = self.spn_f_start.value()
                f_stop = self.spn_f_stop.value()
                freqs = np.logspace(np.log10(f_start), np.log10(f_stop), 350)
                _, mag_db, phase_deg = compute_cascade_tf(freqs, comps["hpf"], comps["lpf"])
                max_mag = float(np.max(mag_db))
                if np.isfinite(max_mag) and max_mag > -85.0:
                    mag_db = mag_db - max_mag
                    mag_db = np.nan_to_num(mag_db, nan=-100.0, posinf=0.0, neginf=-100.0)
                cutoffs = find_bode_cutoffs(
                    freqs, mag_db,
                    target_hp=self.spn_target_hp.value(),
                    target_lp=self.spn_target_lp.value()
                )
                self.bode_canvas.set_measured_response(freqs, mag_db, phase_deg, cutoffs)
                self._process_calibration_results(cutoffs, freqs, mag_db, phase_deg)
                self._process_potentiometer_results(cutoffs)

    def _toggle_live_tuning(self, checked):
        if checked:
            self.btn_live_tune.setText("⏹ Stop Live Tuning Loop")
            self.tabs.setCurrentWidget(self.tab_pot)
            self._start_measurement(continuous=True)
        else:
            self.btn_live_tune.setText("🔄 Live Continuous Tuning (Potentiometer Mode)")
            self._abort_measurement()

    def _start_measurement(self, is_cal=False, continuous=False):
        comps = self._get_current_components()
        is_sim = (self.cmb_sim_mode.currentIndex() == 1)

        # Apply simulation sliders if in sim mode
        if is_sim:
            comps["hpf"]["r1"] *= (self.sld_sim_hp.value() / 100.0)
            comps["lpf"]["r2"] *= (self.sld_sim_lp.value() / 100.0)

        in_dev = self.cmb_in_dev.currentData()
        out_dev = self.cmb_out_dev.currentData()
        sr = int(self.cmb_sr.currentText().split()[0])
        mode = "chirp" if self.cmb_sweep_mode.currentIndex() == 0 else "stepped"
        amp = self.sld_amp.value() / 100.0

        f1 = self.spn_f_start.value()
        f2 = self.spn_f_stop.value()

        # Auto-switch sample rate based on frequency requirements:
        # > 21.6 kHz requires at least 96 kHz sample rate (96 kHz Nyquist is 48 kHz,
        # which cleanly supports the 40 kHz maximum sweep range + 8 kHz guard band oversweep up to 48 kHz).
        if f2 > 21600.0 and sr < 96000:
            idx_96k = self.cmb_sr.findText("96000 Hz")
            if idx_96k >= 0:
                self.cmb_sr.setCurrentIndex(idx_96k)
                sr = 96000
                self.lbl_status.setText("Auto-switched sample rate to 96000 Hz for 40 kHz range (+8 kHz oversweep to 48 kHz).")

        if not continuous:
            self.btn_run.setEnabled(False)
            self.btn_cal.setEnabled(False)
            self.btn_clear_cal.setEnabled(False)
            self.bode_canvas.clear_measured()

        self.btn_abort.setEnabled(True)
        self.progress_bar.setValue(0)
        self.live_log_points = []
        num_pts = self.spn_num_points.value()

        self.worker = MeasurementWorker(
            mode=mode,
            input_device=in_dev,
            output_device=out_dev,
            f_start=f1,
            f_stop=f2,
            num_points=num_pts,
            sample_rate=sr,
            amplitude=amp,
            duration=1.8 if continuous else 2.5,
            is_loopback_cal=is_cal,
            cal_data=self.cal_data,
            is_simulation=is_sim,
            sim_filter_params=comps,
            continuous=continuous
        )

        self.worker.sig_progress.connect(self._on_worker_progress)
        self.worker.sig_point.connect(self._on_worker_point)
        self.worker.sig_finished.connect(self._on_worker_finished)
        self.worker.sig_error.connect(self._on_worker_error)
        self.worker.sig_level.connect(self._on_worker_level)
        self.worker.start()

    def _start_loopback_cal(self):
        reply = QMessageBox.question(
            self, "Loopback Calibration",
            "To calibrate your sound card:\n"
            "1. Connect Audio DAC Out (Green) directly to Mic In (Pink) with a 3.5mm patch cable.\n"
            "2. Keep output volume low (~10% to 15%) to avoid clipping the mic input at 0 dBFS.\n\n"
            "Proceed with loopback calibration?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self._start_measurement(is_cal=True, continuous=False)

    def _clear_loopback_cal(self):
        if self.cal_data is None:
            QMessageBox.information(
                self, "No Calibration Active",
                "There is currently no loopback calibration data stored.\n\n"
                "The system is already operating in Raw (Uncalibrated) mode."
            )
            return

        reply = QMessageBox.question(
            self, "Clear Loopback Calibration",
            "Are you sure you want to clear the stored loopback calibration baseline?\n\n"
            "This will remove the sound card normalization curve and revert all future sweeps to Raw (Uncalibrated) mode.",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.cal_data = None
            self._update_cal_ui_state()
            self.lbl_status.setText("Loopback calibration baseline cleared. Returned to Raw mode.")
            current_banner = self.lbl_bode_summary.text()
            if "Loopback Normalized" in current_banner:
                self.lbl_bode_summary.setText(
                    current_banner.replace("Status: Loopback Normalized", "Status: Raw (Uncalibrated)")
                )
            QMessageBox.information(
                self, "Calibration Cleared",
                "Loopback calibration baseline has been cleared!\n\n"
                "Sweeps will now measure and display Raw (Uncalibrated) sound card measurements."
            )

    def _update_cal_ui_state(self):
        if hasattr(self, 'btn_clear_cal'):
            if self.cal_data is not None:
                self.btn_clear_cal.setText("[!] Clear Cal (Active)")
                self.btn_clear_cal.setStyleSheet(
                    "QPushButton#btn_clear_cal { background-color: #d08770; color: #2e3440; font-weight: bold; border: 1px solid #bf616a; }"
                    "QPushButton#btn_clear_cal:hover { background-color: #ebcb8b; }"
                )
                self.btn_clear_cal.setToolTip("Loopback calibration is ACTIVE. Click to clear baseline and revert to Raw mode.")
            else:
                self.btn_clear_cal.setText("Reset / Clear Cal")
                self.btn_clear_cal.setStyleSheet(
                    "QPushButton#btn_clear_cal { background-color: #3b4252; color: #d8dee9; border: 1px solid #4c566a; }"
                    "QPushButton#btn_clear_cal:hover { background-color: #4c566a; }"
                )
                self.btn_clear_cal.setToolTip("No calibration active. System is in Raw mode.")

    def _abort_measurement(self):
        if self.worker and self.worker.isRunning():
            self.worker.abort()
            self.lbl_status.setText("Aborting measurement...")
            self.btn_abort.setEnabled(False)

        if self.btn_live_tune.isChecked():
            self.btn_live_tune.setChecked(False)
            self.btn_live_tune.setText("🔄 Live Continuous Tuning (Potentiometer Mode)")

        self.btn_run.setEnabled(True)
        self.btn_cal.setEnabled(True)
        self.btn_clear_cal.setEnabled(True)

    def _on_worker_progress(self, pct, status):
        self.progress_bar.setValue(pct)
        self.lbl_status.setText(status)

    def _on_worker_point(self, f, db, ph):
        self.bode_canvas.append_measured_point(f, db, ph)
        if not hasattr(self, 'live_log_points'):
            self.live_log_points = []
        self.live_log_points.append((f, db, ph))
        if len(self.live_log_points) % 2 == 0 or len(self.live_log_points) == 1:
            self._render_live_log()

    def _render_live_log(self):
        target_pts = self.spn_num_points.value()
        curr_count = len(self.live_log_points)
        lines = [
            "=" * 70,
            "CASCADED MFB AUDIO FILTER - LIVE MEASUREMENT LOG",
            "=" * 70,
            f"Sweep Status: Measuring... ({curr_count} of {target_pts} logarithmic points captured)",
            "",
            "Pt #  |  Frequency (Hz)  |  Magnitude (dB)  |  Phase (deg)",
            "-" * 65
        ]
        for idx, (f, m, p) in enumerate(self.live_log_points, start=1):
            lines.append(f"{idx:4d}  |  {f:14.2f}  |  {m:14.2f}  |  {p:11.1f}")
        self.txt_export_preview.setText("\n".join(lines))
        sb = self.txt_export_preview.verticalScrollBar()
        if sb:
            sb.setValue(sb.maximum())

    def _on_worker_level(self, level_db):
        val = int(max(-60, min(0, level_db)))
        self.bar_vu.setValue(val)
        if val > -2:
            self.bar_vu.setStyleSheet("QProgressBar::chunk { background-color: #bf616a; }")
        elif val > -12:
            self.bar_vu.setStyleSheet("QProgressBar::chunk { background-color: #ebcb8b; }")
        else:
            self.bar_vu.setStyleSheet("QProgressBar::chunk { background-color: #a3be8c; }")

    def _on_worker_error(self, err_msg):
        self.btn_run.setEnabled(True)
        self.btn_cal.setEnabled(True)
        self.btn_clear_cal.setEnabled(True)
        self.btn_abort.setEnabled(False)
        if self.btn_live_tune.isChecked():
            self.btn_live_tune.setChecked(False)
            self.btn_live_tune.setText("🔄 Live Continuous Tuning (Potentiometer Mode)")
        self.lbl_status.setText(f"Error: {err_msg}")
        QMessageBox.critical(self, "Measurement Error", err_msg)

    def _on_worker_finished(self, result):
        is_continuous = self.worker.continuous if self.worker else False
        if not is_continuous:
            self.btn_run.setEnabled(True)
            self.btn_cal.setEnabled(True)
            self.btn_clear_cal.setEnabled(True)
            self.btn_abort.setEnabled(False)
            self.progress_bar.setValue(100)
        else:
            self.progress_bar.setValue(100)

        freqs = result["freqs"]
        mag_db = result["mag_db"]
        phase_deg = result["phase_deg"]
        is_cal = result["is_cal"]

        if is_cal:
            self.cal_data = {"freqs": freqs, "mag_db": mag_db}
            self._update_cal_ui_state()
            self.lbl_status.setText("Loopback calibration baseline stored successfully! Reconnect filter.")
            QMessageBox.information(
                self, "Calibration Saved",
                "Loopback calibration baseline stored!\n"
                "Now reconnect the USB sound card to your cascaded filter and click 'Run Single Sweep' or 'Live Continuous Tuning'."
            )
            return

        # 0 dB Peak Normalization: shift maximum magnitude to 0 dB
        max_mag = float(np.max(mag_db))
        if np.isfinite(max_mag) and max_mag > -85.0:
            mag_db = mag_db - max_mag
            mag_db = np.nan_to_num(mag_db, nan=-100.0, posinf=0.0, neginf=-100.0)

        target_hp = self.spn_target_hp.value()
        target_lp = self.spn_target_lp.value()
        cutoffs = find_bode_cutoffs(freqs, mag_db, target_hp=target_hp, target_lp=target_lp)
        self.bode_canvas.set_measured_response(freqs, mag_db, phase_deg, cutoffs)

        self._process_calibration_results(cutoffs, freqs, mag_db, phase_deg)
        self._process_potentiometer_results(cutoffs)

        if not is_continuous:
            self.lbl_status.setText("Measurement and analysis complete!")
        else:
            self.lbl_status.setText("Live Tuning Active: Sweep updated. Turn potentiometer...")

    def _process_calibration_results(self, cutoffs, freqs, mag_db, phase_deg):
        target_hp = self.spn_target_hp.value()
        target_lp = self.spn_target_lp.value()
        comps = self._get_current_components()

        meas_hp = cutoffs.get("fc_hp") if cutoffs else None
        meas_lp = cutoffs.get("fc_lp") if cutoffs else None
        pk_gain = cutoffs.get("peak_gain_db") if cutoffs else None
        bw = cutoffs.get("bandwidth") if cutoffs else None

        hp_str = f"{meas_hp:.1f} Hz" if (meas_hp is not None and not np.isnan(meas_hp)) else "N/A"
        lp_str = f"{meas_lp:.1f} Hz" if (meas_lp is not None and not np.isnan(meas_lp)) else "N/A"
        pk_str = f"{pk_gain:.2f} dB" if (pk_gain is not None and not np.isnan(pk_gain)) else "N/A"
        bw_str = f"{bw:.1f} Hz" if (bw is not None and not np.isnan(bw)) else "N/A"

        cal_status = "0dB Normalized (Loopback Cal)" if self.cal_data else "0dB Peak Normalized"
        if cutoffs and cutoffs.get("is_wideband"):
            hp_round = f"{meas_hp:.0f} Hz" if meas_hp else "N/A"
            lp_round = f"{meas_lp:.0f} Hz" if meas_lp else "N/A"
            self.lbl_bode_summary.setText(
                f"[!] Flat Wideband Loopback Detected: Passband {hp_round} to {lp_round}  |  "
                f"Gain: {pk_str}  |  Click 'Calibrate Loopback' to store baseline"
            )
        else:
            self.lbl_bode_summary.setText(
                f"Target: {target_hp:.1f} Hz – {target_lp:.1f} Hz  |  "
                f"Measured -3dB Cutoffs: HP = {hp_str}, LP = {lp_str}  |  "
                f"Peak Gain: {pk_str}  |  Status: {cal_status}"
            )

        advice = analyze_resistor_calibration(
            target_hp, target_lp, meas_hp, meas_lp, comps["hpf"], comps["lpf"]
        )

        err_hp = advice["hpf"].get("err_percent")
        err_lp = advice["lpf"].get("err_percent")
        err_hp_str = f"{err_hp:+.1f}%" if (err_hp is not None and not np.isnan(err_hp)) else "N/A"
        err_lp_str = f"{err_lp:+.1f}%" if (err_lp is not None and not np.isnan(err_lp)) else "N/A"

        self.lbl_card_hp.setText(
            f"HPF Cutoff:\nTarget: {target_hp:.1f} Hz | Meas: {hp_str}\nError: {err_hp_str}"
        )
        self.lbl_card_lp.setText(
            f"LPF Cutoff:\nTarget: {target_lp:.1f} Hz | Meas: {lp_str}\nError: {err_lp_str}"
        )
        self.lbl_card_gain.setText(
            f"Filter Performance:\nPeak Gain: {pk_str}\nBandwidth: {bw_str}"
        )

        self._populate_resistor_table(advice)
        inst_text = "\n\n".join(advice.get("instructions", []))
        self.txt_instructions.setText(inst_text)

        # Highlight schematic resistors
        hl_map = {}
        if err_hp is not None and abs(err_hp) > 2.0 and "r1" in advice.get("hpf", {}):
            hl_map["R_HP1"] = format_resistance(advice["hpf"]["r1"].get("e96"))
        if err_lp is not None and abs(err_lp) > 2.0 and "r2" in advice.get("lpf", {}):
            hl_map["R_LP2"] = format_resistance(advice["lpf"]["r2"].get("e96"))

        self.schematic_canvas.update_components(comps["hpf"], comps["lpf"], highlights=hl_map)
        self._update_export_preview(cutoffs, advice, freqs, mag_db, phase_deg)

    def _process_potentiometer_results(self, cutoffs):
        if not cutoffs:
            return

        target_hp = self.spn_target_hp.value()
        target_lp = self.spn_target_lp.value()
        meas_hp = cutoffs.get("fc_hp")
        meas_lp = cutoffs.get("fc_lp")
        comps = self._get_current_components()

        hp_pot_name = self.cmb_hp_pot_choice.currentText().split()[0]
        lp_pot_name = self.cmb_lp_pot_choice.currentText().split()[0]
        pot_type_text = self.cmb_pot_type.currentText()
        turns = 25 if "25-Turn" in pot_type_text else (10 if "10-Turn" in pot_type_text else 1)
        pot_nom_text = self.cmb_pot_nominal.currentText()
        pot_max = parse_engineering_value(pot_nom_text) or 50e3

        advice = analyze_potentiometer_tuning(
            target_hp, target_lp, meas_hp, meas_lp, comps["hpf"], comps["lpf"],
            hp_pot_name=hp_pot_name, lp_pot_name=lp_pot_name,
            hp_pot_turns=turns, lp_pot_turns=turns,
            hp_pot_max=pot_max, lp_pot_max=pot_max
        )

        h_info = advice.get("hpf", {})
        l_info = advice.get("lpf", {})

        # HPF Card
        if h_info and meas_hp is not None and not np.isnan(meas_hp):
            err = h_info.get("err_percent", 0.0)
            target_r_str = format_resistance(h_info.get("target_r"))
            curr_r_str = format_resistance(h_info.get("current_r"))
            turns_est = h_info.get("est_turns", 0.0) or 0.0
            direction = h_info.get("direction", "")

            if abs(err) <= 1.0:
                self.lbl_hpf_pot_status.setText(f"Target: {target_hp:.1f} Hz | Live: {meas_hp:.1f} Hz\n[OK] PERFECTLY IN TUNE! ({err:+.1f}%)")
                self.lbl_hpf_pot_status.setStyleSheet("font-size: 13px; font-weight: bold; color: #a3be8c; padding: 4px;")
                self.lbl_hpf_pot_action.setText("[OK] HPF Cutoff aligned! Lock the potentiometer screw.")
                self.lbl_hpf_pot_action.setStyleSheet("font-size: 12px; color: #a3be8c; background: #24273a; padding: 8px; border-radius: 4px; border: 1px solid #a3be8c;")
            else:
                color = "#ebcb8b" if abs(err) <= 5.0 else "#bf616a"
                sign = "[+] HIGH" if err > 0 else "[-] LOW"
                self.lbl_hpf_pot_status.setText(f"Target: {target_hp:.1f} Hz | Live: {meas_hp:.1f} Hz\n{sign}: {err:+.1f}% off target")
                self.lbl_hpf_pot_status.setStyleSheet(f"font-size: 13px; font-weight: bold; color: {color}; padding: 4px;")
                act_msg = f"{direction}\n{h_info.get('action', '')}\n(Turn approx {turns_est:.1f} turns on {turns}-turn trimmer)"
                self.lbl_hpf_pot_action.setText(act_msg)
                self.lbl_hpf_pot_action.setStyleSheet("font-size: 12px; color: #eceff4; background: #24273a; padding: 8px; border-radius: 4px;")

            self.lbl_hpf_pot_target_r.setText(f"Target Pot Resistance: {target_r_str}  (Current: {curr_r_str})")
        else:
            self.lbl_hpf_pot_status.setText(f"Target: {target_hp:.1f} Hz | Live: Not detected\n[!] Waiting for valid cutoff measurement...")
            self.lbl_hpf_pot_status.setStyleSheet("font-size: 13px; font-weight: bold; color: #ebcb8b; padding: 4px;")
            self.lbl_hpf_pot_action.setText("Check input volume or run calibration sweep to detect HPF -3dB point.")
            self.lbl_hpf_pot_action.setStyleSheet("font-size: 12px; color: #eceff4; background: #24273a; padding: 8px; border-radius: 4px;")
            self.lbl_hpf_pot_target_r.setText("Target Pot Resistance: N/A")

        # LPF Card
        if l_info and meas_lp is not None and not np.isnan(meas_lp):
            err = l_info.get("err_percent", 0.0)
            target_r_str = format_resistance(l_info.get("target_r"))
            curr_r_str = format_resistance(l_info.get("current_r"))
            turns_est = l_info.get("est_turns", 0.0) or 0.0
            direction = l_info.get("direction", "")

            if abs(err) <= 1.0:
                self.lbl_lpf_pot_status.setText(f"Target: {target_lp:.1f} Hz | Live: {meas_lp:.1f} Hz\n[OK] PERFECTLY IN TUNE! ({err:+.1f}%)")
                self.lbl_lpf_pot_status.setStyleSheet("font-size: 13px; font-weight: bold; color: #a3be8c; padding: 4px;")
                self.lbl_lpf_pot_action.setText("[OK] LPF Cutoff aligned! Lock the potentiometer screw.")
                self.lbl_lpf_pot_action.setStyleSheet("font-size: 12px; color: #a3be8c; background: #24273a; padding: 8px; border-radius: 4px; border: 1px solid #a3be8c;")
            else:
                color = "#ebcb8b" if abs(err) <= 5.0 else "#bf616a"
                sign = "[+] HIGH" if err > 0 else "[-] LOW"
                self.lbl_lpf_pot_status.setText(f"Target: {target_lp:.1f} Hz | Live: {meas_lp:.1f} Hz\n{sign}: {err:+.1f}% off target")
                self.lbl_lpf_pot_status.setStyleSheet(f"font-size: 13px; font-weight: bold; color: {color}; padding: 4px;")
                act_msg = f"{direction}\n{l_info.get('action', '')}\n(Turn approx {turns_est:.1f} turns on {turns}-turn trimmer)"
                self.lbl_lpf_pot_action.setText(act_msg)
                self.lbl_lpf_pot_action.setStyleSheet("font-size: 12px; color: #eceff4; background: #24273a; padding: 8px; border-radius: 4px;")

            self.lbl_lpf_pot_target_r.setText(f"Target Pot Resistance: {target_r_str}  (Current: {curr_r_str})")
        else:
            self.lbl_lpf_pot_status.setText(f"Target: {target_lp:.1f} Hz | Live: Not detected\n[!] Waiting for valid cutoff measurement...")
            self.lbl_lpf_pot_status.setStyleSheet("font-size: 13px; font-weight: bold; color: #ebcb8b; padding: 4px;")
            self.lbl_lpf_pot_action.setText("Check input volume or run calibration sweep to detect LPF -3dB point.")
            self.lbl_lpf_pot_action.setStyleSheet("font-size: 12px; color: #eceff4; background: #24273a; padding: 8px; border-radius: 4px;")
            self.lbl_lpf_pot_target_r.setText("Target Pot Resistance: N/A")

        # Multimeter Instructions
        target_hp_r_str = format_resistance(h_info.get('target_r')) if h_info else "N/A"
        target_lp_r_str = format_resistance(l_info.get('target_r')) if l_info else "N/A"
        dmm_lines = [
            "📋 DIGITAL MULTIMETER (DMM) RESISTANCE SETUP GUIDE:",
            "--------------------------------------------------",
            "1. Power OFF the filter circuit before probing with a multimeter.",
            f"2. HPF Trimpot ({hp_pot_name}): Place DMM probes across wiper & ground terminal. Dial until it reads: {target_hp_r_str}.",
            f"3. LPF Trimpot ({lp_pot_name}): Place DMM probes across wiper & summing pin. Dial until it reads: {target_lp_r_str}.",
            "4. Power back ON and verify the response on the live Bode plot."
        ]
        self.txt_pot_instructions.setText("\n".join(dmm_lines))

    def _populate_resistor_table(self, advice):
        rows = [
            ("R_HP1", "HPF Ground Shunt", advice["hpf"].get("r1")),
            ("R_HP2", "HPF OpAmp Feedback", advice["hpf"].get("r2")),
            ("R_LP1", "LPF Input Resistor", advice["lpf"].get("r1")),
            ("R_LP2", "LPF Series Inverting", advice["lpf"].get("r2")),
            ("R_LP3", "LPF Node Feedback", advice["lpf"].get("r3")),
        ]

        for i, (name, role, data) in enumerate(rows):
            if not data:
                continue
            r_curr = format_resistance(data.get("current"))
            r_ideal = format_resistance(data.get("ideal"))
            r_e96 = format_resistance(data.get("e96"))

            p_trim = data.get("parallel_trim")
            p_str = f"{format_resistance(p_trim['standard_e96'])} across R" if p_trim else "N/A (R too small)"

            s_trim = data.get("series_trim")
            s_str = f"+ {format_resistance(s_trim['standard_e96'])} in series" if s_trim else "N/A"

            self.table_resistors.setItem(i, 0, QTableWidgetItem(name))
            self.table_resistors.setItem(i, 1, QTableWidgetItem(role))
            self.table_resistors.setItem(i, 2, QTableWidgetItem(r_curr))
            self.table_resistors.setItem(i, 3, QTableWidgetItem(r_ideal))
            self.table_resistors.setItem(i, 4, QTableWidgetItem(r_e96))
            self.table_resistors.setItem(i, 5, QTableWidgetItem(p_str))
            self.table_resistors.setItem(i, 6, QTableWidgetItem(s_str))

    def _update_export_preview(self, cutoffs, advice, freqs, mag_db, phase_deg):
        meas_hp = cutoffs.get("fc_hp") if cutoffs else None
        meas_lp = cutoffs.get("fc_lp") if cutoffs else None
        pk_gain = cutoffs.get("peak_gain_db") if cutoffs else None
        bw = cutoffs.get("bandwidth") if cutoffs else None

        hp_str = f"{meas_hp:.1f} Hz" if (meas_hp is not None and not np.isnan(meas_hp)) else "N/A"
        lp_str = f"{meas_lp:.1f} Hz" if (meas_lp is not None and not np.isnan(meas_lp)) else "N/A"
        pk_str = f"{pk_gain:.2f} dB" if (pk_gain is not None and not np.isnan(pk_gain)) else "N/A"
        bw_str = f"{bw:.1f} Hz" if (bw is not None and not np.isnan(bw)) else "N/A"

        lines = [
            "=" * 70,
            "CASCADED MFB AUDIO FILTER BODE & CALIBRATION REPORT",
            "=" * 70,
            f"Target HP Cutoff: {self.spn_target_hp.value():.1f} Hz",
            f"Target LP Cutoff: {self.spn_target_lp.value():.1f} Hz",
            f"Measured HP Cutoff: {hp_str}",
            f"Measured LP Cutoff: {lp_str}",
            f"Peak Passband Gain: {pk_str}",
            f"Measured Bandwidth: {bw_str}",
            "",
            "POTENTIOMETER / TRIMPOT DIAL-IN TARGETS:",
            "-" * 70,
            f"HPF Potentiometer (R_HP1): Set to {self.lbl_hpf_pot_target_r.text()}",
            f"LPF Potentiometer (R_LP2): Set to {self.lbl_lpf_pot_target_r.text()}",
            "",
            "RESISTOR TUNING ADVICE:",
            "-" * 70,
        ]
        for inst in advice.get("instructions", []):
            lines.append(inst)
            lines.append("")

        lines.append(f"FULL MEASURED BODE DATA LOG (All {len(freqs)} Logarithmically Spaced Points):")
        lines.append("Pt #  |  Frequency (Hz)  |  Magnitude (dB)  |  Phase (deg)")
        lines.append("-" * 65)
        for idx, (f, m, p) in enumerate(zip(freqs, mag_db, phase_deg), start=1):
            lines.append(f"{idx:4d}  |  {f:14.2f}  |  {m:14.2f}  |  {p:11.1f}")

        self.txt_export_preview.setText("\n".join(lines))

    def _copy_log_to_clipboard(self):
        text = self.txt_export_preview.toPlainText()
        if text:
            from PyQt5.QtWidgets import QApplication
            QApplication.clipboard().setText(text)
            self.lbl_status.setText("Full measurement log copied to clipboard!")
            QMessageBox.information(self, "Copied", "Full data log copied to clipboard!")

    def _export_csv(self):
        if self.bode_canvas.measured_data is None:
            QMessageBox.warning(self, "No Data", "No measurement data available to export.")
            return

        path, _ = QFileDialog.getSaveFileName(self, "Export Bode Data", "bode_measurement.csv", "CSV Files (*.csv)")
        if not path:
            return

        try:
            m = self.bode_canvas.measured_data
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Frequency_Hz", "Magnitude_dB", "Phase_deg"])
                for freq, mag, ph in zip(m["freqs"], m["mag_db"], m["phase_deg"]):
                    writer.writerow([f"{freq:.2f}", f"{mag:.3f}", f"{ph:.2f}"])
            QMessageBox.information(self, "Export Successful", f"Saved data to {path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    def _export_plot_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Bode Plot", "bode_plot.png", "Images (*.png *.pdf)")
        if not path:
            return
        try:
            self.bode_canvas.figure.savefig(path, dpi=300, facecolor=self.bode_canvas.figure.get_facecolor())
            QMessageBox.information(self, "Saved", f"Bode plot saved to {path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def _export_report(self):
        text = self.txt_export_preview.toPlainText()
        if not text:
            QMessageBox.warning(self, "No Report", "No calibration report available to save.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Calibration Report", "calibration_report.txt", "Text Files (*.txt)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            QMessageBox.information(self, "Saved", f"Report saved to {path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))
