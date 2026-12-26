"""
Embedded Matplotlib Bode Plot Widget for PyQt5.
Plots Magnitude (dB) and Phase (deg) vs Log Frequency (10 Hz - 30 kHz).
Overlays Target (Theoretical) and Measured curves with -3 dB cutoff markers.
"""

import os
import tempfile
# Ensure Matplotlib config dir is writable
os.environ.setdefault('MPLCONFIGDIR', tempfile.gettempdir())

import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel
from PyQt5.QtCore import Qt


class BodePlotWidget(QWidget):
    """
    Interactive Bode Plot Widget with dual subplots (Magnitude dB & Phase deg).
    """
    def __init__(self, parent=None):
        super().__init__(parent)

        # Style figure with dark slate theme
        self.figure = Figure(figsize=(8, 6), facecolor='#1e1e2e')
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet("""
            QToolBar { background-color: #2e3440; border: none; border-radius: 4px; padding: 2px; }
            QToolButton { color: #eceff4; background: transparent; border-radius: 3px; }
            QToolButton:hover { background-color: #434c5e; }
        """)

        # Subplots: Top for Magnitude, Bottom for Phase
        self.ax_mag = self.figure.add_subplot(2, 1, 1)
        self.ax_phase = self.figure.add_subplot(2, 1, 2, sharex=self.ax_mag)

        self._init_axes()

        # Layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        # Stored data
        self.target_data = None
        self.measured_data = None
        self.cutoffs_target = None
        self.cutoffs_measured = None

        # Hover coordinate cursor
        self.canvas.mpl_connect('motion_notify_event', self._on_hover)
        self.lbl_cursor = QLabel("Frequency: --- Hz | Magnitude: --- dB | Phase: --- °")
        self.lbl_cursor.setStyleSheet("color: #88c0d0; font-family: Consolas; font-size: 11px;")
        layout.addWidget(self.lbl_cursor)

    def _init_axes(self):
        for ax in (self.ax_mag, self.ax_phase):
            ax.set_facecolor('#24273a')
            ax.set_xscale('log')
            ax.set_xlim(0.1, 40000.0)
            ax.tick_params(colors='#d8dee9', labelsize=9)
            ax.grid(True, which='major', color='#3b4252', linestyle='-', linewidth=0.8)
            ax.grid(True, which='minor', color='#2e3440', linestyle=':', linewidth=0.5)
            for spine in ax.spines.values():
                spine.set_color('#4c566a')

        self.ax_mag.set_ylabel("Magnitude (dB)", color='#88c0d0', fontsize=10, fontweight='bold')
        self.ax_mag.set_ylim(-65.0, 10.0)
        self.ax_mag.axhline(0, color='#4c566a', linestyle='--', linewidth=1.0, alpha=0.7)

        self.ax_phase.set_xlabel("Frequency (Hz)", color='#88c0d0', fontsize=10, fontweight='bold')
        self.ax_phase.set_ylabel("Phase (deg)", color='#88c0d0', fontsize=10, fontweight='bold')
        self.ax_phase.set_ylim(-200.0, 200.0)
        self.figure.tight_layout()

    def set_target_response(self, freqs, mag_db, phase_deg, cutoffs=None):
        """Store and plot theoretical target curve."""
        self.target_data = {
            "freqs": freqs,
            "mag_db": mag_db,
            "phase_deg": phase_deg
        }
        self.cutoffs_target = cutoffs
        self.redraw()

    def set_measured_response(self, freqs, mag_db, phase_deg, cutoffs=None):
        """Store and plot real measured sound card curve (0 dB Peak Normalized)."""
        clean_mag = np.nan_to_num(mag_db, nan=-100.0, posinf=0.0, neginf=-100.0)
        max_m = float(np.max(clean_mag)) if len(clean_mag) > 0 else 0.0
        if np.isfinite(max_m) and max_m > -85.0 and not np.isclose(max_m, 0.0, atol=1e-3):
            clean_mag = clean_mag - max_m
        self.measured_data = {
            "freqs": np.array(freqs, dtype=np.float64),
            "mag_db": clean_mag,
            "phase_deg": np.array(phase_deg, dtype=np.float64)
        }
        self.cutoffs_measured = cutoffs
        self.redraw()

    def clear_measured(self):
        self.measured_data = None
        self.cutoffs_measured = None
        self.redraw()

    def append_measured_point(self, freq, mag_db, phase_deg):
        """For stepped sine sweep: dynamic point-by-point live plotting."""
        if self.measured_data is None:
            self.measured_data = {
                "freqs": np.array([freq]),
                "mag_db": np.array([mag_db]),
                "phase_deg": np.array([phase_deg])
            }
        else:
            self.measured_data["freqs"] = np.append(self.measured_data["freqs"], freq)
            self.measured_data["mag_db"] = np.append(self.measured_data["mag_db"], mag_db)
            self.measured_data["phase_deg"] = np.append(self.measured_data["phase_deg"], phase_deg)
        self.redraw()

    def redraw(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.ax_mag.clear()
            self.ax_phase.clear()
            self._init_axes()

        # Determine dynamic x limits based on plotted data
        x_min = 0.1
        x_max = 40000.0
        if self.target_data is not None and len(self.target_data["freqs"]) > 0:
            x_min = min(x_min, float(self.target_data["freqs"][0]))
            x_max = max(x_max, float(self.target_data["freqs"][-1]))
        if self.measured_data is not None and len(self.measured_data["freqs"]) > 0:
            x_min = min(x_min, float(self.measured_data["freqs"][0]))
            x_max = max(x_max, float(self.measured_data["freqs"][-1]))
        x_min = max(0.05, x_min)

        for ax in (self.ax_mag, self.ax_phase):
            ax.set_xlim(x_min, x_max)

        # Plot Target Curves
        if self.target_data is not None:
            tf = self.target_data["freqs"]
            tm = self.target_data["mag_db"]
            tp = self.target_data["phase_deg"]
            self.ax_mag.plot(tf, tm, color='#81a1c1', linestyle='--', linewidth=2.0,
                             label="Target Theory (Ideal)", alpha=0.9)
            self.ax_phase.plot(tf, tp, color='#81a1c1', linestyle='--', linewidth=1.5,
                              label="Target Phase", alpha=0.8)

            # Target cutoff markers
            if self.cutoffs_target:
                f_hp = self.cutoffs_target.get("fc_hp")
                f_lp = self.cutoffs_target.get("fc_lp")
                if f_hp and x_min <= f_hp <= x_max:
                    self.ax_mag.axvline(f_hp, color='#81a1c1', linestyle=':', linewidth=1.2)
                    self.ax_mag.text(f_hp * 1.05, -50, f"Target HP\n{f_hp:.1f}Hz",
                                     color='#81a1c1', fontsize=8)
                if f_lp and x_min <= f_lp <= x_max:
                    self.ax_mag.axvline(f_lp, color='#81a1c1', linestyle=':', linewidth=1.2)
                    self.ax_mag.text(f_lp * 1.05, -50, f"Target LP\n{f_lp:.1f}Hz",
                                     color='#81a1c1', fontsize=8)

        # Plot Measured Curves
        if self.measured_data is not None:
            mf = self.measured_data["freqs"]
            mm = self.measured_data["mag_db"]
            mp = self.measured_data["phase_deg"]
            self.ax_mag.plot(mf, mm, color='#a3be8c', linestyle='-', linewidth=2.5,
                             label="Measured (Sound Card Live)", marker='o' if len(mf) < 50 else None,
                             markersize=3)
            self.ax_phase.plot(mf, mp, color='#b48ead', linestyle='-', linewidth=1.8,
                              label="Measured Phase")

            # Measured cutoff markers
            if self.cutoffs_measured:
                m_hp = self.cutoffs_measured.get("fc_hp")
                m_lp = self.cutoffs_measured.get("fc_lp")
                pk_gain = self.cutoffs_measured.get("peak_gain_db")
                if pk_gain is None or np.isnan(pk_gain):
                    pk_gain = 0.0

                # Draw -3 dB threshold
                ref_db = pk_gain - 3.01
                self.ax_mag.axhline(ref_db, color='#ebcb8b', linestyle='-.', linewidth=1.0,
                                    label=f"-3dB Cutoff Line ({ref_db:.1f} dB)")

                if m_hp is not None and not np.isnan(m_hp) and x_min <= m_hp <= x_max:
                    self.ax_mag.axvline(m_hp, color='#ebcb8b', linestyle='-', linewidth=1.5)
                    self.ax_mag.plot(m_hp, ref_db, marker='X', color='#ebcb8b', markersize=8)
                    self.ax_mag.text(m_hp * 0.65, ref_db + 2, f"Meas HP\n{m_hp:.1f}Hz",
                                     color='#ebcb8b', fontsize=8, fontweight='bold')
                if m_lp is not None and not np.isnan(m_lp) and x_min <= m_lp <= x_max:
                    self.ax_mag.axvline(m_lp, color='#ebcb8b', linestyle='-', linewidth=1.5)
                    self.ax_mag.plot(m_lp, ref_db, marker='X', color='#ebcb8b', markersize=8)
                    self.ax_mag.text(m_lp * 1.05, ref_db + 2, f"Meas LP\n{m_lp:.1f}Hz",
                                     color='#ebcb8b', fontsize=8, fontweight='bold')

        self.ax_mag.legend(loc='lower left', facecolor='#2e3440', edgecolor='#4c566a',
                           labelcolor='#eceff4', fontsize=8)
        self.ax_phase.legend(loc='lower left', facecolor='#2e3440', edgecolor='#4c566a',
                             labelcolor='#eceff4', fontsize=8)
        self.figure.tight_layout()
        self.canvas.draw()

    def _on_hover(self, event):
        if event.inaxes in (self.ax_mag, self.ax_phase) and event.xdata is not None and event.ydata is not None:
            freq = float(event.xdata)
            y_val = float(event.ydata)
            if event.inaxes == self.ax_mag:
                self.lbl_cursor.setText(f"Frequency: {freq:.1f} Hz | Magnitude: {y_val:.2f} dB")
            else:
                self.lbl_cursor.setText(f"Frequency: {freq:.1f} Hz | Phase: {y_val:.1f} deg")
