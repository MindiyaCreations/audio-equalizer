"""
Interactive Vector Schematic Canvas for Cascaded MFB Audio Filter.
Renders high-contrast, scalable schematic with dynamic resistor labels and highlighting.
"""

from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor, QFont, QPainterPath
from PyQt5.QtCore import Qt, QRectF, QPointF
from e_series import format_resistance, format_capacitance


class SchematicCanvas(QWidget):
    """
    Renders the cascaded 2nd-order MFB High-Pass and Low-Pass filter schematic.
    Dynamically highlights resistors that need tuning.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(320)
        self.setMinimumWidth(720)
        self.hpf_values = {"r1": 21e3, "r2": 93.1e3, "c_hp": 12e-9}
        self.lpf_values = {"r1": 21e3, "r2": 82.5e3, "r3": 21e3, "c1": 12e-9, "c2": 1.2e-9}
        self.highlight_resistors = {}  # e.g. {"R_HP1": "22.6 kΩ", "R_LP2": "91.2 kΩ"}
        self.pot_resistors = ["R_HP1", "R_LP2"]  # Resistors configured as potentiometers

    def update_components(self, hpf_values, lpf_values, highlights=None, pot_resistors=None):
        self.hpf_values = dict(hpf_values)
        self.lpf_values = dict(lpf_values)
        self.highlight_resistors = dict(highlights) if highlights else {}
        if pot_resistors is not None:
            self.pot_resistors = list(pot_resistors)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Background
        w = self.width()
        h = self.height()
        bg_color = QColor("#1e1e2e")  # Modern engineering dark slate
        painter.fillRect(0, 0, w, h, bg_color)

        # Coordinate scaling to fit 900x320 virtual canvas
        scale_x = w / 920.0
        scale_y = h / 320.0
        scale = min(scale_x, scale_y)
        painter.scale(scale, scale)

        offset_x = (w / scale - 920.0) / 2.0
        painter.translate(offset_x, 0)

        # Draw Title and Stage Boxes
        self._draw_stage_boxes(painter)

        # Draw HPF Stage
        self._draw_hpf_stage(painter, x_offset=30, y_offset=40)

        # Draw LPF Stage
        self._draw_lpf_stage(painter, x_offset=460, y_offset=40)

        # Draw Sound Card Interface Callouts
        self._draw_soundcard_io(painter)

    def _draw_stage_boxes(self, painter):
        font = QFont("Segoe UI", 10, QFont.Bold)
        painter.setFont(font)

        # HPF Box
        painter.setPen(QPen(QColor("#3b4252"), 1, Qt.DashLine))
        painter.setBrush(QColor(46, 52, 64, 70))
        painter.drawRoundedRect(25, 30, 410, 245, 8, 8)
        painter.setPen(QColor("#88c0d0"))
        painter.drawText(35, 52, "STAGE 1: High-Pass Filter (MFB 2nd-Order)")

        # LPF Box
        painter.setPen(QPen(QColor("#3b4252"), 1, Qt.DashLine))
        painter.drawRoundedRect(455, 30, 440, 245, 8, 8)
        painter.setPen(QColor("#a3be8c"))
        painter.drawText(465, 52, "STAGE 2: Low-Pass Filter (MFB 2nd-Order)")

    def _draw_hpf_stage(self, painter, x_offset, y_offset):
        pen_wire = QPen(QColor("#d8dee9"), 2)
        painter.setPen(pen_wire)

        # Input line: (0, 110) -> C1 -> Node Vx (140, 110)
        c_val = format_capacitance(self.hpf_values.get("c_hp", 12e-9))
        self._draw_wire(painter, x_offset + 5, y_offset + 90, x_offset + 45, y_offset + 90)
        self._draw_cap(painter, x_offset + 45, y_offset + 90, "C1", c_val)
        self._draw_wire(painter, x_offset + 65, y_offset + 90, x_offset + 105, y_offset + 90)
        self._draw_cap(painter, x_offset + 105, y_offset + 90, "C2", c_val)

        # Node Vx is at x_offset + 85, y_offset + 90
        vx_x = x_offset + 85
        vx_y = y_offset + 90
        self._draw_node(painter, vx_x, vx_y)

        # From Vx down to R1 (Ground shunt)
        r1_val = format_resistance(self.hpf_values.get("r1", 21e3))
        r1_hl = "R_HP1" in self.highlight_resistors
        r1_pot = "R_HP1" in self.pot_resistors
        self._draw_wire(painter, vx_x, vx_y, vx_x, y_offset + 140)
        self._draw_resistor(painter, vx_x, y_offset + 140, "R_HP1\n(Shunt)", r1_val, vertical=True, highlight=r1_hl, is_pot=r1_pot)
        self._draw_ground(painter, vx_x, y_offset + 205)

        # From Vx up to C3 feedback
        self._draw_wire(painter, vx_x, vx_y, vx_x, y_offset + 40)
        self._draw_wire(painter, vx_x, y_offset + 40, x_offset + 160, y_offset + 40)
        self._draw_cap(painter, x_offset + 160, y_offset + 40, "C3", c_val)
        self._draw_wire(painter, x_offset + 180, y_offset + 40, x_offset + 340, y_offset + 40)
        self._draw_wire(painter, x_offset + 340, y_offset + 40, x_offset + 340, y_offset + 90)

        # Op-Amp
        op_x = x_offset + 220
        op_y = y_offset + 90
        self._draw_opamp(painter, op_x, op_y, "U_HP\nNE5532")

        # C2 to Opamp inverting (-)
        self._draw_wire(painter, x_offset + 125, y_offset + 90, op_x - 40, op_y - 15)

        # Opamp non-inverting (+) to Ground
        self._draw_wire(painter, op_x - 40, op_y + 15, op_x - 65, op_y + 15)
        self._draw_ground(painter, op_x - 65, op_y + 20)

        # R2 Feedback (from (-) to Output)
        r2_val = format_resistance(self.hpf_values.get("r2", 93.1e3))
        r2_hl = "R_HP2" in self.highlight_resistors
        r2_pot = "R_HP2" in self.pot_resistors
        self._draw_wire(painter, op_x - 25, op_y - 15, op_x - 25, y_offset + 60)
        self._draw_wire(painter, op_x - 25, y_offset + 60, op_x + 10, y_offset + 60)
        self._draw_resistor(painter, op_x + 10, y_offset + 60, "R_HP2 (Feedback)", r2_val, vertical=False, highlight=r2_hl, is_pot=r2_pot)
        self._draw_wire(painter, op_x + 70, y_offset + 60, op_x + 90, y_offset + 60)
        self._draw_wire(painter, op_x + 90, y_offset + 60, op_x + 90, op_y)

        # Opamp output
        self._draw_wire(painter, op_x + 40, op_y, x_offset + 380, op_y)
        self._draw_node(painter, x_offset + 340, op_y)

    def _draw_lpf_stage(self, painter, x_offset, y_offset):
        pen_wire = QPen(QColor("#d8dee9"), 2)
        painter.setPen(pen_wire)

        # Intermediate link from HPF out to LPF in
        r1_val = format_resistance(self.lpf_values.get("r1", 21e3))
        r2_val = format_resistance(self.lpf_values.get("r2", 82.5e3))
        r3_val = format_resistance(self.lpf_values.get("r3", 21e3))
        c1_val = format_capacitance(self.lpf_values.get("c1", 12e-9))
        c2_val = format_capacitance(self.lpf_values.get("c2", 1.2e-9))

        r1_hl = "R_LP1" in self.highlight_resistors
        r2_hl = "R_LP2" in self.highlight_resistors
        r3_hl = "R_LP3" in self.highlight_resistors
        r1_pot = "R_LP1" in self.pot_resistors
        r2_pot = "R_LP2" in self.pot_resistors
        r3_pot = "R_LP3" in self.pot_resistors

        # Input resistor R1
        self._draw_wire(painter, x_offset - 50, y_offset + 90, x_offset + 10, y_offset + 90)
        self._draw_resistor(painter, x_offset + 10, y_offset + 90, "R_LP1 (In)", r1_val, vertical=False, highlight=r1_hl, is_pot=r1_pot)
        self._draw_wire(painter, x_offset + 70, y_offset + 90, x_offset + 105, y_offset + 90)

        # Summing Node Vy
        vy_x = x_offset + 105
        vy_y = y_offset + 90
        self._draw_node(painter, vy_x, vy_y)

        # Series resistor R2
        self._draw_wire(painter, vy_x, vy_y, x_offset + 125, y_offset + 90)
        self._draw_resistor(painter, x_offset + 125, y_offset + 90, "R_LP2 (Ser)", r2_val, vertical=False, highlight=r2_hl, is_pot=r2_pot)

        # C1 to Ground from Node Vy
        self._draw_wire(painter, vy_x, vy_y, vy_x, y_offset + 140)
        self._draw_cap(painter, vy_x - 10, y_offset + 140, "C1 (Shunt)", c1_val, vertical=True)
        self._draw_ground(painter, vy_x, y_offset + 205)

        # R3 Feedback from Node Vy to Output
        self._draw_wire(painter, vy_x, vy_y, vy_x, y_offset + 40)
        self._draw_wire(painter, vy_x, y_offset + 40, x_offset + 160, y_offset + 40)
        self._draw_resistor(painter, x_offset + 160, y_offset + 40, "R_LP3 (Feedback)", r3_val, vertical=False, highlight=r3_hl, is_pot=r3_pot)
        self._draw_wire(painter, x_offset + 220, y_offset + 40, x_offset + 370, y_offset + 40)
        self._draw_wire(painter, x_offset + 370, y_offset + 40, x_offset + 370, y_offset + 90)

        # Op-Amp
        op_x = x_offset + 265
        op_y = y_offset + 90
        self._draw_opamp(painter, op_x, op_y, "U_LP\nNE5532")

        # R2 to OpAmp inverting (-)
        self._draw_wire(painter, x_offset + 185, y_offset + 90, op_x - 40, op_y - 15)

        # OpAmp non-inverting (+) to Ground
        self._draw_wire(painter, op_x - 40, op_y + 15, op_x - 65, op_y + 15)
        self._draw_ground(painter, op_x - 65, op_y + 20)

        # C2 Feedback across OpAmp
        self._draw_wire(painter, op_x - 25, op_y - 15, op_x - 25, y_offset + 65)
        self._draw_wire(painter, op_x - 25, y_offset + 65, op_x + 10, y_offset + 65)
        self._draw_cap(painter, op_x + 10, y_offset + 65, "C2", c2_val)
        self._draw_wire(painter, op_x + 30, y_offset + 65, op_x + 65, y_offset + 65)
        self._draw_wire(painter, op_x + 65, y_offset + 65, op_x + 65, op_y)

        # Final Output
        self._draw_wire(painter, op_x + 40, op_y, x_offset + 400, op_y)
        self._draw_node(painter, x_offset + 370, op_y)

    def _draw_soundcard_io(self, painter):
        font = QFont("Segoe UI", 9, QFont.Bold)
        painter.setFont(font)

        # Input Callout (Sound card DAC Out -> Filter In)
        painter.setPen(QPen(QColor("#81a1c1"), 1))
        painter.setBrush(QColor("#434c5e"))
        painter.drawRoundedRect(5, 105, 55, 45, 5, 5)
        painter.setPen(QColor("#eceff4"))
        painter.drawText(10, 123, "DAC OUT")
        painter.setFont(QFont("Segoe UI", 7))
        painter.drawText(12, 140, "USB Green")

        # Output Callout (Filter Out -> Sound card Mic/Line In)
        painter.setFont(font)
        painter.setPen(QPen(QColor("#a3be8c"), 1))
        painter.drawRoundedRect(865, 105, 50, 45, 5, 5)
        painter.setPen(QColor("#eceff4"))
        painter.drawText(870, 123, "MIC IN")
        painter.setFont(QFont("Segoe UI", 7))
        painter.drawText(872, 140, "USB Pink")

    def _draw_opamp(self, painter, x, y, label):
        path = QPainterPath()
        path.moveTo(x - 40, y - 35)
        path.lineTo(x + 40, y)
        path.lineTo(x - 40, y + 35)
        path.closeSubpath()

        painter.setPen(QPen(QColor("#88c0d0"), 2))
        painter.setBrush(QColor("#2e3440"))
        painter.drawPath(path)

        painter.setPen(QColor("#eceff4"))
        painter.setFont(QFont("Segoe UI", 10, QFont.Bold))
        painter.drawText(int(x - 32), int(y - 10), "–")
        painter.drawText(int(x - 33), int(y + 20), "+")

        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(QColor("#d8dee9"))
        painter.drawText(int(x - 12), int(y - 5), "NE5532")

    def _draw_resistor(self, painter, x, y, label, val_str, vertical=False, highlight=False, is_pot=False):
        painter.save()
        painter.translate(x, y)
        if vertical:
            painter.rotate(90)

        pen_color = QColor("#ebcb8b") if highlight else QColor("#d8dee9")
        pen_width = 3 if highlight else 2
        painter.setPen(QPen(pen_color, pen_width))
        painter.setBrush(QColor("#bf616a") if highlight else QColor("#3b4252"))

        # Draw resistor box
        painter.drawRoundedRect(0, -9, 60, 18, 3, 3)

        # If potentiometer, draw diagonal arrow through resistor
        if is_pot:
            painter.setPen(QPen(QColor("#a3be8c"), 2))
            painter.drawLine(8, 14, 52, -14)
            painter.drawLine(52, -14, 42, -14)
            painter.drawLine(52, -14, 52, -4)

        painter.rotate(-90 if vertical else 0)
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold if highlight else QFont.Normal))
        text_color = QColor("#ebcb8b") if highlight else QColor("#eceff4")
        painter.setPen(text_color)

        tag = " [POT]" if is_pot else ""
        if vertical:
            painter.drawText(15, 5, val_str)
            painter.setFont(QFont("Segoe UI", 7))
            painter.setPen(QColor("#88c0d0"))
            painter.drawText(15, 20, (label + tag).replace("\n", " "))
        else:
            painter.drawText(-10, -14, label + tag)
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            painter.setPen(QColor("#a3be8c") if not highlight else QColor("#ebcb8b"))
            painter.drawText(5, 24, val_str)

        painter.restore()

    def _draw_cap(self, painter, x, y, label, val_str, vertical=False):
        painter.save()
        painter.translate(x, y)
        if vertical:
            painter.rotate(90)

        painter.setPen(QPen(QColor("#81a1c1"), 2))
        painter.drawLine(0, -12, 0, 12)
        painter.drawLine(8, -12, 8, 12)

        painter.rotate(-90 if vertical else 0)
        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(QColor("#eceff4"))
        if vertical:
            painter.drawText(14, 5, f"{label}: {val_str}")
        else:
            painter.drawText(-5, -15, label)
            painter.drawText(-5, 22, val_str)

        painter.restore()

    def _draw_wire(self, painter, x1, y1, x2, y2):
        painter.drawLine(int(x1), int(y1), int(x2), int(y2))

    def _draw_node(self, painter, x, y):
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#88c0d0"))
        painter.drawEllipse(QPointF(x, y), 3.5, 3.5)

    def _draw_ground(self, painter, x, y):
        painter.setPen(QPen(QColor("#d8dee9"), 2))
        painter.drawLine(int(x), int(y), int(x), int(y + 8))
        painter.drawLine(int(x - 12), int(y + 8), int(x + 12), int(y + 8))
        painter.drawLine(int(x - 8), int(y + 13), int(x + 8), int(y + 13))
        painter.drawLine(int(x - 3), int(y + 18), int(x + 3), int(y + 18))

