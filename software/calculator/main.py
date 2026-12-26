import tkinter as tk
from tkinter import ttk
import math

# ==========================================
# E-SERIES STANDARD VALUES
# ==========================================

E12_BASE = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]
E96_BASE = [
    1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18,
    1.21, 1.24, 1.27, 1.30, 1.33, 1.37, 1.40, 1.43,
    1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74,
    1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10,
    2.15, 2.21, 2.26, 2.32, 2.37, 2.43, 2.49, 2.55,
    2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
    3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74,
    3.83, 3.92, 4.02, 4.12, 4.22, 4.32, 4.42, 4.53,
    4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49,
    5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65,
    6.81, 6.98, 7.15, 7.32, 7.50, 7.68, 7.87, 8.06,
    8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76,
]


def _build_series(base, exp_min, exp_max):
    values = []
    for exp in range(exp_min, exp_max + 1):
        for b in base:
            values.append(round(b * (10 ** exp), 14))
    values.sort()
    return values


# Capacitors: 1 pF – 1000 µF
E12_CAPS = _build_series(E12_BASE, -12, -3)

# Resistors: 1 Ω – 10 MΩ  (E96)
E96_RESISTORS = _build_series(E96_BASE, 0, 7)

# Practical resistor limits (outside these → design is unrealisable)
R_MIN = 100         # 100 Ω
R_MAX = 1_000_000   # 1 MΩ


def nearest_e(value, series):
    """Nearest value in an E-series list."""
    return min(series, key=lambda v: abs(v - value))


def is_valid_r(r):
    return R_MIN <= r <= R_MAX


# ==========================================
# FORMATTING HELPERS
# ==========================================

def _fmt_c(f):
    if f >= 1e-6:
        return f"{f * 1e6:.3g} µF"
    if f >= 1e-9:
        return f"{f * 1e9:.3g} nF"
    return f"{f * 1e12:.3g} pF"


def _fmt_r(r):
    if r >= 1e6:
        return f"{r / 1e6:.3g} MΩ"
    if r >= 1e3:
        return f"{r / 1e3:.3g} kΩ"
    return f"{r:.3g} Ω"


# ==========================================
# FILTER MATH  (E12 caps → E24 resistors)
# ==========================================

def calculate_lp(fc, c2_std):
    """
    2nd-order unity-gain Butterworth Low-Pass MFB.
    c2_std must be an E12 value.
    Returns (result_dict | None, [warnings]).
    """
    warnings = []
    c1_std = nearest_e(10 * c2_std, E12_CAPS)

    a, b, gain = math.sqrt(2), 1.0, 1.0
    disc = (a * c1_std) ** 2 - 4 * b * c1_std * c2_std * (1 + gain)
    if disc < 0:
        return None, ["Discriminant < 0 — try a larger C2."]

    denom = 4 * math.pi * fc * b * c1_std * c2_std
    r2_i = (a * c1_std - math.sqrt(disc)) / denom
    r1_i = r2_i / gain
    r3_i = 1.0 / (4 * math.pi ** 2 * fc ** 2 * c1_std * c2_std * r2_i * b)

    for name, r in [("R1", r1_i), ("R2", r2_i), ("R3", r3_i)]:
        if not is_valid_r(r):
            return None, [f"{name} ideal {_fmt_r(r)} is outside practical range "
                          f"({_fmt_r(R_MIN)}–{_fmt_r(R_MAX)})."]

    r1, r2, r3 = (nearest_e(r, E96_RESISTORS) for r in (r1_i, r2_i, r3_i))

    for name, ideal, std in [("R1", r1_i, r1), ("R2", r2_i, r2), ("R3", r3_i, r3)]:
        err = abs(ideal - std) / ideal * 100
        if err > 2:
            warnings.append(f"{name}: ideal {_fmt_r(ideal)} → E96 {_fmt_r(std)} ({err:.1f}% off)")

    # Back-calculate actual fc and Q from standard components
    # For unity-gain MFB LP: fc_act = 1/(2π√(R1·R3·C1·C2)), Q = fc_act·π·C2·(R1+R3+R1·R3/R2·... )
    # Simpler: use the standard 2nd-order TF coefficients
    #   ω0 = 1/sqrt(R1*R3*C1*C2),  Q = sqrt(R1*R3*C1*C2) / (C2*(R1+R3) + C1*R3*(1+gain))
    try:
        w0_act = 1.0 / math.sqrt(r1 * r3 * c1_std * c2_std)
        fc_act = w0_act / (2 * math.pi)
        denom_q = c1_std * (r1 + 2 * r3) if gain == 1.0 else c1_std * (r1 + r3 * (1 + gain))
        q_act = math.sqrt(r1 * r3 * c1_std * c2_std) / denom_q
    except (ZeroDivisionError, ValueError):
        fc_act, q_act = None, None

    return {"C1": c1_std, "C2": c2_std, "C3": None,
            "R1": r1, "R2": r2, "R3": r3,
            "fc_act": fc_act, "Q_act": q_act}, warnings


def calculate_hp(fc, c_std):
    """
    2nd-order unity-gain Butterworth High-Pass MFB (all three caps equal).
    c_std must be an E12 value.
    Returns (result_dict | None, [warnings]).
    """
    warnings = []
    q = 1.0 / math.sqrt(2)

    r1_i = 1.0 / (2 * math.pi * fc * c_std * 3 * q)
    r2_i = (3 * q) / (2 * math.pi * fc * c_std)

    for name, r in [("R1", r1_i), ("R2", r2_i)]:
        if not is_valid_r(r):
            return None, [f"{name} ideal {_fmt_r(r)} is outside practical range "
                          f"({_fmt_r(R_MIN)}–{_fmt_r(R_MAX)})."]

    r1, r2 = (nearest_e(r, E96_RESISTORS) for r in (r1_i, r2_i))

    for name, ideal, std in [("R1", r1_i, r1), ("R2", r2_i, r2)]:
        err = abs(ideal - std) / ideal * 100
        if err > 2:
            warnings.append(f"{name}: ideal {_fmt_r(ideal)} → E96 {_fmt_r(std)} ({err:.1f}% off)")

    # Back-calculate actual fc and Q from standard components
    # Unity-gain HP MFB with equal caps C: ω0 = 1/(C·√(R1·R2)),  Q = √(R1·R2)/(R1+R2) / (1/ω0·...)
    # Standard 2nd-order HP MFB (equal caps, equal-component form):
    #   ω0 = 1/(C·√(R1·R2)),  Q = √(R1·R2) / (3·R1)   →  simplified form
    try:
        w0_act = 1.0 / (c_std * math.sqrt(r1 * r2))
        fc_act = w0_act / (2 * math.pi)
        q_act = math.sqrt(r1 * r2) / (r1 + r2) * 1.0  # unity-gain HP MFB
        # More precise: Q = (1/3)·√(R2/R1)  for equal-cap unity-gain HP MFB
        q_act = (1.0 / 3.0) * math.sqrt(r2 / r1)
    except (ZeroDivisionError, ValueError):
        fc_act, q_act = None, None

    return {"C1": c_std, "C2": c_std, "C3": c_std,
            "R1": r1, "R2": r2, "R3": None,
            "fc_act": fc_act, "Q_act": q_act}, warnings


def find_valid_design(fc, filter_type, preferred_c):
    """
    Snap preferred_c to the nearest E12 value and try to get valid resistors.
    If that fails, walk up/down the E12 list until a valid set is found.
    Returns (result_dict | None, [warnings], recalc_note | None).
    """
    c_std = nearest_e(preferred_c, E12_CAPS)
    calc = calculate_lp if filter_type == "Low-Pass" else calculate_hp
    res, warn = calc(fc, c_std)

    if res is not None:
        note = None if abs(c_std - preferred_c) / preferred_c < 1e-9 else \
               f"Cap snapped {_fmt_c(preferred_c)} → {_fmt_c(c_std)} (nearest E12)"
        return res, warn, note

    # Walk E12 neighbours (up to ±12 steps = more than a decade in either direction)
    idx = min(range(len(E12_CAPS)), key=lambda i: abs(E12_CAPS[i] - preferred_c))
    for delta in range(1, 13):
        for direction in (-1, +1):
            ni = idx + direction * delta
            if 0 <= ni < len(E12_CAPS):
                c_try = E12_CAPS[ni]
                res, warn = calc(fc, c_try)
                if res is not None:
                    note = (f"↺ Recalculated: {_fmt_c(preferred_c)} gave out-of-range resistors. "
                            f"Using E12 cap {_fmt_c(c_try)} instead.")
                    return res, warn, note

    return None, ["No E12 cap yields valid E24 resistors at this frequency. "
                  "Try a different cutoff."], None


# ==========================================
# GUI CALLBACK
# ==========================================

# Keep a reference to the last successful result for logging
_last_result = {}


def save_log():
    """Append current values to filter_log.txt next to main.py."""
    import os, datetime
    if not _last_result:
        return
    r = _last_result
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "filter_log.txt")
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"\n{'='*60}",
        f"  {ts}  —  {r['filter_type']}  |  Target fc = {r['fc_target']:.2f} Hz",
        f"{'='*60}",
        f"  C1  : {r['C1']}",
        f"  C2  : {r['C2']}",
        f"  C3  : {r['C3']}",
        f"  R1  : {r['R1']}",
        f"  R2  : {r['R2']}",
        f"  R3  : {r['R3']}",
        f"  Actual fc : {r['fc_act']}",
        f"  fc error  : {r['fc_err']}",
        f"  Q factor  : {r['Q_act']}",
    ]
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    btn_save.config(text="✓ Saved!")
    root.after(1500, lambda: btn_save.config(text="💾  Save to Log"))


def perform_calculation(*args):
    global _last_result
    try:
        fc = float(entry_fc.get())
        c_nf = float(entry_c.get())
        filter_type = combo_type.get()

        if fc <= 0 or c_nf <= 0:
            return

        res, warnings, recalc_note = find_valid_design(fc, filter_type, c_nf * 1e-9)

        lbl_recalc.config(text="")
        lbl_status.config(text="", foreground=CLR_FG2)

        if res is None:
            lbl_status.config(text="⚠  " + "  ".join(warnings), foreground=CLR_WARN)
            for v in (val_c1, val_c2, val_c3, val_r1, val_r2, val_r3):
                v.config(text="---")
            _last_result = {}
            return

        if recalc_note:
            lbl_recalc.config(text=recalc_note)
        if warnings:
            lbl_status.config(text="⚠  " + "  |  ".join(warnings), foreground=CLR_WARN)

        if filter_type == "Low-Pass":
            c1_txt = _fmt_c(res["C1"]) + "  [E12]"
            c2_txt = _fmt_c(res["C2"]) + "  [E12]"
            c3_txt = "N/A  (Wire)"
            r1_txt = _fmt_r(res["R1"]) + "  [E96]"
            r2_txt = _fmt_r(res["R2"]) + "  [E96]"
            r3_txt = _fmt_r(res["R3"]) + "  [E96]"
        else:
            c1_txt = _fmt_c(res["C1"]) + "  [E12]"
            c2_txt = _fmt_c(res["C2"]) + "  [E12]"
            c3_txt = _fmt_c(res["C3"]) + "  [E12]"
            r1_txt = _fmt_r(res["R1"]) + "  [E96]"
            r2_txt = _fmt_r(res["R2"]) + "  [E96]"
            r3_txt = "N/A  (Wire)"

        val_c1.config(text=c1_txt)
        val_c2.config(text=c2_txt)
        val_c3.config(text=c3_txt)
        val_r1.config(text=r1_txt)
        val_r2.config(text=r2_txt)
        val_r3.config(text=r3_txt)

        # --- Performance metrics ---
        fc_act = res.get("fc_act")
        q_act  = res.get("Q_act")
        fc_err_txt = "---"
        fc_act_txt = "---"
        q_txt      = "---"

        if fc_act is not None:
            fc_err = (fc_act - fc) / fc * 100
            fc_act_txt = f"{fc_act:.2f} Hz"
            fc_err_txt = f"{fc_err:+.2f}%"
            val_fc_act.config(text=fc_act_txt)
            val_fc_err.config(text=fc_err_txt,
                              foreground=(CLR_ERR if abs(fc_err) > 5 else CLR_ACCENT))
        else:
            val_fc_act.config(text="---")
            val_fc_err.config(text="---", foreground=CLR_ACCENT)

        if q_act is not None:
            q_txt = f"{q_act:.4f}"
            val_q.config(text=q_txt)
        else:
            val_q.config(text="---")

        # Store for log
        _last_result = {
            "filter_type": filter_type, "fc_target": fc,
            "C1": c1_txt, "C2": c2_txt, "C3": c3_txt,
            "R1": r1_txt, "R2": r2_txt, "R3": r3_txt,
            "fc_act": fc_act_txt, "fc_err": fc_err_txt, "Q_act": q_txt,
        }

        # Redraw circuit with current values
        draw_circuit(circuit_canvas, filter_type, res)


    except (ValueError, ZeroDivisionError):
        pass



# ==========================================
# COLOUR PALETTE  —  Instrument / Engineering Dark
# ==========================================
#  Base:    deep charcoal progression
#  Accent:  phosphor green (oscilloscope feel)
#  Warn:    amber   |  Error: coral red
#  Button:  muted teal
CLR_BG       = "#0f1117"   # window background
CLR_PANEL    = "#181b24"   # card / panel
CLR_PANEL2   = "#1e2230"   # slightly lighter panel (inputs)
CLR_BORDER   = "#2a2f42"   # panel border
CLR_DIVIDER  = "#252a3a"   # inner dividers
CLR_FG       = "#dde3f0"   # primary text  (cool near-white)
CLR_FG2      = "#8b95b0"   # secondary / dim text
CLR_ACCENT   = "#38bdf8"   # sky blue  — result values
CLR_ACCENT2  = "#0ea5e9"   # mid blue  — hover / refs
CLR_WARN     = "#f9c74f"   # amber — warnings
CLR_ERR      = "#ff6b6b"   # coral red — errors
CLR_BTN      = "#0c1f38"   # dark navy — button bg
CLR_BTN_FG   = "#38bdf8"   # sky blue  — button text
CLR_BTN_ACT  = "#091525"   # button active bg
CLR_ENTRY    = "#12151f"   # entry field bg
CLR_CURSOR   = "#38bdf8"   # text cursor


# ==========================================
# CIRCUIT SCHEMATIC DRAWING
# ==========================================
def draw_circuit(canvas, filter_type, res=None):
    """Render an annotated MFB schematic on a tkinter Canvas."""
    canvas.delete("all")
    W = int(canvas["width"])
    H = int(canvas["height"])

    # Colour palette (inline so function is self-contained)
    bg    = CLR_PANEL
    wire  = CLR_FG
    comp  = CLR_ACCENT
    acc2  = CLR_ACCENT2
    dim   = CLR_FG2

    # ---- primitives ------------------------------------------------
    def R_h(x1, y, x2, name, val=""):
        pad = (x2 - x1) * 0.2
        rx1, rx2 = x1 + pad, x2 - pad
        canvas.create_line(x1, y, rx1, y, fill=wire, width=2)
        canvas.create_line(rx2, y, x2, y, fill=wire, width=2)
        canvas.create_rectangle(rx1, y-7, rx2, y+7,
                                outline=comp, fill=CLR_BG, width=2)
        mid = (x1 + x2) // 2
        canvas.create_text(mid, y - 17, text=name,
                           fill=comp, font=("Courier", 8, "bold"))
        if val:
            canvas.create_text(mid, y + 20, text=val,
                               fill=dim, font=("Courier", 7))

    def R_v(x, y1, y2, name, val=""):
        pad = (y2 - y1) * 0.2
        ry1, ry2 = y1 + pad, y2 - pad
        canvas.create_line(x, y1, x, ry1, fill=wire, width=2)
        canvas.create_line(x, ry2, x, y2, fill=wire, width=2)
        canvas.create_rectangle(x-7, ry1, x+7, ry2,
                                outline=comp, fill=CLR_BG, width=2)
        mid = (y1 + y2) // 2
        canvas.create_text(x + 18, mid, text=name,
                           fill=comp, font=("Courier", 8, "bold"), anchor="w")
        if val:
            canvas.create_text(x + 18, mid + 14, text=val,
                               fill=dim, font=("Courier", 7), anchor="w")

    def C_h(x1, y, x2, name, val=""):
        mid, gap = (x1 + x2) // 2, 7
        canvas.create_line(x1, y, mid - gap, y, fill=wire, width=2)
        canvas.create_line(mid + gap, y, x2, y, fill=wire, width=2)
        canvas.create_line(mid - gap, y - 13, mid - gap, y + 13, fill=comp, width=3)
        canvas.create_line(mid + gap, y - 13, mid + gap, y + 13, fill=comp, width=3)
        canvas.create_text(mid, y - 20, text=name,
                           fill=comp, font=("Courier", 8, "bold"))
        if val:
            canvas.create_text(mid, y + 20, text=val,
                               fill=dim, font=("Courier", 7))

    def C_v(x, y1, y2, name, val=""):
        mid, gap = (y1 + y2) // 2, 7
        canvas.create_line(x, y1, x, mid - gap, fill=wire, width=2)
        canvas.create_line(x, mid + gap, x, y2, fill=wire, width=2)
        canvas.create_line(x - 13, mid - gap, x + 13, mid - gap, fill=comp, width=3)
        canvas.create_line(x - 13, mid + gap, x + 13, mid + gap, fill=comp, width=3)
        canvas.create_text(x + 20, mid, text=name,
                           fill=comp, font=("Courier", 8, "bold"), anchor="w")
        if val:
            canvas.create_text(x + 20, mid + 14, text=val,
                               fill=dim, font=("Courier", 7), anchor="w")

    def Wh(x1, y, x2):
        canvas.create_line(x1, y, x2, y, fill=wire, width=2)

    def Wv(x, y1, y2):
        canvas.create_line(x, y1, x, y2, fill=wire, width=2)

    def gnd(x, y):
        canvas.create_line(x, y, x, y + 8, fill=wire, width=2)
        for i, hw in enumerate([14, 9, 4]):
            canvas.create_line(x - hw, y + 8 + i*5, x + hw, y + 8 + i*5,
                               fill=wire, width=2)

    def dot(x, y):
        canvas.create_oval(x-3, y-3, x+3, y+3, fill=comp, outline="")

    def opamp(xL, yC):
        """Returns (inv_x, inv_y, ninv_x, ninv_y, out_x, out_y)."""
        h, oR = 42, xL + 65
        canvas.create_polygon(
            [xL, yC - h, xL, yC + h, oR, yC],
            outline=comp, fill=CLR_BG, width=2)
        canvas.create_text(xL + 12, yC - h//2,
                           text="−", fill=comp, font=("Arial", 12, "bold"))
        canvas.create_text(xL + 12, yC + h//2,
                           text="+", fill=comp, font=("Arial", 12, "bold"))
        canvas.create_text((xL + oR)//2, yC + h + 12,
                           text="U1", fill=dim, font=("Courier", 8))
        return xL, yC - h//2, xL, yC + h//2, oR, yC

    def val_of(key):
        if res and key in res and res[key] not in (None, "---", ""):
            return str(res[key])
        return ""

    # ---- LP MFB schematic -----------------------------------------
    if filter_type == "Low-Pass":
        y_main, y_fb, y_gnd = 95, 25, 178
        oa_xL, oa_yC = 360, 112
        inv_x, inv_y, ninv_x, ninv_y, out_x, out_y = opamp(oa_xL, oa_yC)

        # Vin
        canvas.create_text(14, y_main, text="Vin",
                           fill=dim, font=("Courier", 9, "bold"), anchor="w")
        Wh(40, y_main, 65)

        # R1: 65 → 140
        R_h(65, y_main, 140, "R1", val_of("R1"))
        nodeA_x = 150
        Wh(140, y_main, nodeA_x)
        dot(nodeA_x, y_main)

        # R3: 150 → 270 (Op-Amp In)
        R_h(nodeA_x, y_main, 270, "R3", val_of("R3"))
        Wh(270, y_main, inv_x)
        if inv_y != y_main:
            Wv(inv_x, y_main, inv_y)

        # C2: nodeA → GND (vertical shunt)
        Wv(nodeA_x, y_main, y_main + 18)
        C_v(nodeA_x, y_main + 18, y_gnd - 22, "C2", val_of("C2"))
        gnd(nodeA_x, y_gnd - 22)

        # Feedback path: Vout → C1 → nodeA (top arc)
        Wv(out_x, out_y, y_fb)
        c1_cx = (nodeA_x + out_x) // 2
        Wh(nodeA_x, y_fb, c1_cx - 32)
        C_h(c1_cx - 32, y_fb, c1_cx + 32, "C1", val_of("C1"))
        Wh(c1_cx + 32, y_fb, out_x)
        Wv(nodeA_x, y_fb, y_main)  # join down to nodeA

        # V+ → GND
        Wv(ninv_x, ninv_y, ninv_y + 30)
        gnd(ninv_x, ninv_y + 30)

        # Vout label
        Wh(out_x, out_y, out_x + 38)
        canvas.create_text(out_x + 50, out_y, text="Vout",
                           fill=dim, font=("Courier", 9, "bold"), anchor="w")

        # R2 note (equals R1 at unity gain, shown as text)
        canvas.create_text(nodeA_x + 6, y_fb + 12, text="R2=R1",
                           fill=dim, font=("Courier", 7), anchor="w")

        canvas.create_text(W//2, H - 10,
                           text="Low-Pass MFB  ·  Rauch topology  ·  E12 Caps / E96 Resistors",
                           fill=dim, font=("Arial", 7))

    # ---- HP MFB schematic -----------------------------------------
    else:
        y_main, y_fb, y_gnd = 88, 22, 178
        oa_xL, oa_yC = 385, 106
        inv_x, inv_y, ninv_x, ninv_y, out_x, out_y = opamp(oa_xL, oa_yC)

        # Vin
        canvas.create_text(14, y_main, text="Vin",
                           fill=dim, font=("Courier", 9, "bold"), anchor="w")
        Wh(40, y_main, 60)

        # C1: 60 → 115
        C_h(60, y_main, 115, "C1", val_of("C1"))
        nodeA_x = 122
        Wh(115, y_main, nodeA_x)
        dot(nodeA_x, y_main)

        # C2: 122 → 188
        C_h(nodeA_x, y_main, 188, "C2", val_of("C2"))
        nodeB_x = 196
        Wh(188, y_main, nodeB_x)
        dot(nodeB_x, y_main)

        # C3: 196 → 264
        C_h(nodeB_x, y_main, 264, "C3", val_of("C3"))
        Wh(264, y_main, inv_x)
        if inv_y != y_main:
            Wv(inv_x, y_main, inv_y)

        # R1: nodeB → GND (shunt)
        Wv(nodeB_x, y_main, y_main + 18)
        R_v(nodeB_x, y_main + 18, y_gnd - 22, "R1", val_of("R1"))
        gnd(nodeB_x, y_gnd - 22)

        # R2: feedback from Vout → nodeA (top path)
        Wv(out_x, out_y, y_fb)
        Wv(nodeA_x, y_fb, y_main)
        r2_mid = (nodeA_x + out_x) // 2
        Wh(nodeA_x, y_fb, r2_mid - 38)
        R_h(r2_mid - 38, y_fb, r2_mid + 38, "R2", val_of("R2"))
        Wh(r2_mid + 38, y_fb, out_x)

        # V+ → GND
        Wv(ninv_x, ninv_y, ninv_y + 30)
        gnd(ninv_x, ninv_y + 30)

        # Vout label
        Wh(out_x, out_y, out_x + 35)
        canvas.create_text(out_x + 48, out_y, text="Vout",
                           fill=dim, font=("Courier", 9, "bold"), anchor="w")

        canvas.create_text(W//2, H - 10,
                           text="High-Pass MFB  ·  C1=C2=C3  ·  E12 Caps / E96 Resistors",
                           fill=dim, font=("Arial", 7))



# ==========================================
# ROOT
# ==========================================
root = tk.Tk()
root.title("MFB Filter Calculator  —  E12 Caps / E96 Resistors")
root.geometry("590x890")
root.resizable(False, False)
root.configure(bg=CLR_BG)


# ==========================================
# THEME HELPERS
# ==========================================
def make_frame(parent, title, bg=None, **kw):
    """Styled LabelFrame."""
    _bg = bg or CLR_PANEL
    return tk.LabelFrame(
        parent, text=f"  {title}  ",
        bg=_bg, fg=CLR_FG2,
        font=("Courier", 8, "bold"),
        highlightbackground=CLR_BORDER, highlightthickness=1,
        relief="flat", bd=0,
        **kw
    )


def lbl(parent, text="", style="normal", bg=None, **kw):
    """Styled tk.Label."""
    _bg = bg or CLR_PANEL
    styles = {
        "normal":  (CLR_FG,     ("Arial", 10)),
        "result":  (CLR_ACCENT, ("Courier", 11, "bold")),
        "note":    (CLR_FG2,    ("Arial", 8, "italic")),
        "head":    (CLR_FG2,    ("Courier", 8, "bold")),
        "warn":    (CLR_WARN,   ("Arial", 9)),
    }
    fg, font = styles.get(style, styles["normal"])
    return tk.Label(parent, text=text, fg=fg, bg=_bg, font=font, **kw)


def entry_widget(parent, **kw):
    return tk.Entry(parent, width=17,
                    bg=CLR_ENTRY, fg=CLR_FG,
                    insertbackground=CLR_CURSOR,
                    relief="flat", font=("Courier", 10),
                    highlightbackground=CLR_BORDER,
                    highlightthickness=1,
                    **kw)


# ==========================================
# TITLE BANNER
# ==========================================
banner = tk.Frame(root, bg=CLR_PANEL, pady=10)
banner.pack(fill="x")
tk.Label(banner, text="MFB FILTER CALCULATOR",
         fg=CLR_ACCENT, bg=CLR_PANEL,
         font=("Courier", 14, "bold")).pack()
tk.Label(banner, text="E12 Capacitors  ·  E96 Resistors  ·  Butterworth",
         fg=CLR_FG2, bg=CLR_PANEL,
         font=("Courier", 8)).pack()
tk.Frame(root, bg=CLR_BORDER, height=1).pack(fill="x")


# ==========================================
# INPUTS
# ==========================================
frame_inputs = make_frame(root, "TARGET PARAMETERS", bg=CLR_PANEL2,
                          padx=18, pady=10)
frame_inputs.pack(fill="x", padx=14, pady=(12, 4))

lbl(frame_inputs, "Filter Type:", bg=CLR_PANEL2).grid(
    row=0, column=0, sticky="w", pady=6)
combo_type = ttk.Combobox(frame_inputs, values=["Low-Pass", "High-Pass"],
                          state="readonly", width=15)
combo_type.set("Low-Pass")
combo_type.grid(row=0, column=1, padx=10, pady=6)
combo_type.bind("<<ComboboxSelected>>", perform_calculation)

lbl(frame_inputs, "Cutoff Frequency (Hz):", bg=CLR_PANEL2).grid(
    row=1, column=0, sticky="w", pady=6)
entry_fc = entry_widget(frame_inputs)
entry_fc.insert(0, "300")
entry_fc.grid(row=1, column=1, padx=10, pady=6)
entry_fc.bind("<KeyRelease>", perform_calculation)

lbl(frame_inputs, "Base Cap Value (nF):", bg=CLR_PANEL2).grid(
    row=2, column=0, sticky="w", pady=6)
entry_c = entry_widget(frame_inputs)
entry_c.insert(0, "10")
entry_c.grid(row=2, column=1, padx=10, pady=6)
entry_c.bind("<KeyRelease>", perform_calculation)
lbl(frame_inputs, "nearest E12 used", style="note", bg=CLR_PANEL2).grid(
    row=2, column=2, sticky="w", padx=6)


# ==========================================
# RECALC NOTICE
# ==========================================
lbl_recalc = tk.Label(root, text="", fg=CLR_WARN, bg=CLR_BG,
                      font=("Arial", 8, "italic"),
                      wraplength=560, justify="left")
lbl_recalc.pack(fill="x", padx=14)


# ==========================================
# COMPONENTS
# ==========================================
frame_outputs = make_frame(root, "STANDARD COMPONENTS  ·  PER STAGE",
                           padx=16, pady=8)
frame_outputs.pack(fill="x", padx=14, pady=4)

component_labels = [
    ("C1", "Input / Feedback"),
    ("C2", "GND / Feedback"),
    ("C3", "Series"),
    ("R1", "Input / GND"),
    ("R2", "Feedback"),
    ("R3", "Op-Amp In"),
]
out_vars = []
for i, (ref, desc) in enumerate(component_labels):
    # Two-part label: ref in accent mono, desc in dim
    row_frame = tk.Frame(frame_outputs, bg=CLR_PANEL)
    row_frame.grid(row=i, column=0, sticky="w", pady=1)
    tk.Label(row_frame, text=f"{ref} ", fg=CLR_ACCENT2, bg=CLR_PANEL,
             font=("Courier", 10, "bold")).pack(side="left")
    tk.Label(row_frame, text=f"({desc})", fg=CLR_FG2, bg=CLR_PANEL,
             font=("Arial", 9)).pack(side="left")
    val_lbl = tk.Label(frame_outputs, text="---",
                       fg=CLR_ACCENT, bg=CLR_PANEL,
                       font=("Courier", 11, "bold"), anchor="e")
    val_lbl.grid(row=i, column=1, padx=16, pady=1, sticky="e")
    out_vars.append(val_lbl)

val_c1, val_c2, val_c3, val_r1, val_r2, val_r3 = out_vars
frame_outputs.columnconfigure(1, weight=1)


# ==========================================
# PERFORMANCE
# ==========================================
frame_perf = make_frame(root, "ACTUAL PERFORMANCE  ·  FROM STD COMPONENTS",
                        padx=16, pady=8)
frame_perf.pack(fill="x", padx=14, pady=4)

perf_rows = [
    ("Actual fc",     "Cutoff Frequency", "fc_act"),
    ("fc Error",      "vs. target",       "fc_err"),
    ("Q Factor",      "quality factor",   "q"),
]
perf_labels = {}
for i, (ref, desc, key) in enumerate(perf_rows):
    row_frame = tk.Frame(frame_perf, bg=CLR_PANEL)
    row_frame.grid(row=i, column=0, sticky="w", pady=1)
    tk.Label(row_frame, text=f"{ref} ", fg=CLR_ACCENT2, bg=CLR_PANEL,
             font=("Courier", 10, "bold")).pack(side="left")
    tk.Label(row_frame, text=f"({desc})", fg=CLR_FG2, bg=CLR_PANEL,
             font=("Arial", 9)).pack(side="left")
    val_lbl = tk.Label(frame_perf, text="---",
                       fg=CLR_ACCENT, bg=CLR_PANEL,
                       font=("Courier", 11, "bold"), anchor="e")
    val_lbl.grid(row=i, column=1, padx=16, pady=1, sticky="e")
    perf_labels[key] = val_lbl

val_fc_act = perf_labels["fc_act"]
val_fc_err = perf_labels["fc_err"]
val_q      = perf_labels["q"]
frame_perf.columnconfigure(1, weight=1)


# ==========================================
# CIRCUIT DIAGRAM
# ==========================================
frame_circuit = make_frame(root, "MFB CIRCUIT SCHEMATIC", padx=10, pady=8)
frame_circuit.pack(fill="x", padx=14, pady=4)

circuit_canvas = tk.Canvas(
    frame_circuit, width=560, height=200,
    bg=CLR_PANEL, highlightthickness=0
)
circuit_canvas.pack(pady=4)


# ==========================================
# BOTTOM BAR  (button + status)
# ==========================================
tk.Frame(root, bg=CLR_BORDER, height=1).pack(fill="x", pady=(8, 0))
bottom_bar = tk.Frame(root, bg=CLR_PANEL, pady=8)
bottom_bar.pack(fill="x")

btn_save = tk.Button(
    bottom_bar, text="▼  SAVE TO LOG",
    command=save_log,
    bg=CLR_BTN, fg=CLR_BTN_FG,
    activebackground=CLR_BTN_ACT, activeforeground=CLR_ACCENT,
    font=("Courier", 9, "bold"), relief="flat",
    padx=16, pady=7, cursor="hand2",
    highlightbackground=CLR_ACCENT2, highlightthickness=1,
)
btn_save.pack(side="left", padx=14)

lbl_status = tk.Label(bottom_bar, text="", fg=CLR_FG2, bg=CLR_PANEL,
                      font=("Arial", 8), wraplength=400,
                      justify="left", anchor="w")
lbl_status.pack(side="left", padx=8, fill="x", expand=True)


# ==========================================
# COMBOBOX STYLE  (best-effort on macOS)
# ==========================================
style = ttk.Style()
try:
    style.theme_use("clam")
except Exception:
    pass
style.configure("TCombobox",
                fieldbackground=CLR_ENTRY, background=CLR_PANEL2,
                foreground=CLR_FG, selectbackground=CLR_BTN,
                selectforeground=CLR_ACCENT, arrowcolor=CLR_ACCENT2)


# ==========================================
# INITIAL RUN
# ==========================================
perform_calculation()
root.mainloop()