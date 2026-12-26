"""
E-Series Standard Values and Component Utilities for Resistor/Capacitor Tuning
"""

import math

# E12 standard values (10% tolerance typical for capacitors)
E12_BASE = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]

# E24 standard values (5% tolerance)
E24_BASE = [
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1
]

# E96 standard values (1% precision resistors)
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

def build_series(base, exp_min, exp_max):
    values = []
    for exp in range(exp_min, exp_max + 1):
        for b in base:
            values.append(round(b * (10 ** exp), 12))
    values.sort()
    return values

# Capacitors: 1 pF to 1000 µF
E12_CAPS = build_series(E12_BASE, -12, -3)

# Resistors: 1 Ω to 10 MΩ
E12_RESISTORS = build_series(E12_BASE, 0, 7)
E24_RESISTORS = build_series(E24_BASE, 0, 7)
E96_RESISTORS = build_series(E96_BASE, 0, 7)

R_MIN = 100.0        # 100 Ω
R_MAX = 2_000_000.0  # 2 MΩ

def nearest_standard(value, series):
    """Find the nearest standard value in a given series list."""
    if value <= 0:
        return series[0]
    return min(series, key=lambda v: abs(v - value))

def nearest_e96(value):
    return nearest_standard(value, E96_RESISTORS)

def nearest_e24(value):
    return nearest_standard(value, E24_RESISTORS)

def nearest_e12(value):
    return nearest_standard(value, E12_RESISTORS)

def nearest_e12_cap(value):
    return nearest_standard(value, E12_CAPS)

def format_resistance(r):
    """Format resistance value with appropriate unit (Ω, kΩ, MΩ)."""
    if r is None or math.isnan(r) or r <= 0:
        return "N/A"
    if r >= 1e6:
        return f"{r / 1e6:.3f} MΩ" if (r / 1e6) < 10 else f"{r / 1e6:.2f} MΩ"
    if r >= 1e3:
        return f"{r / 1e3:.3f} kΩ" if (r / 1e3) < 10 else f"{r / 1e3:.2f} kΩ"
    return f"{r:.1f} Ω"

def format_capacitance(c):
    """Format capacitance value with appropriate unit (pF, nF, µF)."""
    if c is None or math.isnan(c) or c <= 0:
        return "N/A"
    if c >= 1e-6:
        return f"{c * 1e6:.3g} µF"
    if c >= 1e-9:
        return f"{c * 1e9:.3g} nF"
    return f"{c * 1e12:.3g} pF"

def parse_engineering_value(text):
    """Parse text like '10k', '4.12k', '100', '12n', '120p' to float."""
    if not text:
        return None
    s = str(text).strip().lower()
    s = s.replace('ω', '').replace('ohm', '').replace('f', '').strip()
    multiplier = 1.0
    if s.endswith('m') and not s.endswith('meg'):
        multiplier = 1e6 if 'meg' in s else 1e-3
    if 'meg' in s or s.endswith('m'):
        multiplier = 1e6
        s = s.replace('meg', '').replace('m', '')
    elif s.endswith('k'):
        multiplier = 1e3
        s = s[:-1]
    elif s.endswith('u') or s.endswith('µ'):
        multiplier = 1e-6
        s = s[:-1]
    elif s.endswith('n'):
        multiplier = 1e-9
        s = s[:-1]
    elif s.endswith('p'):
        multiplier = 1e-12
        s = s[:-1]
    
    try:
        return float(s) * multiplier
    except ValueError:
        return None

def calc_parallel(r1, r2):
    """Calculate equivalent parallel resistance."""
    if r1 <= 0 or r2 <= 0:
        return 0.0
    return (r1 * r2) / (r1 + r2)

def calc_parallel_trim(r_current, r_target):
    """
    Calculate the parallel trim resistor required to lower r_current to r_target.
    Returns (r_trim_ideal, r_trim_e96, actual_result_r) or None if target >= current.
    """
    if r_target >= r_current or r_target <= 0 or r_current <= 0:
        return None
    r_trim_ideal = (r_current * r_target) / (r_current - r_target)
    r_trim_e96 = nearest_e96(r_trim_ideal)
    r_actual = calc_parallel(r_current, r_trim_e96)
    return {
        'ideal': r_trim_ideal,
        'standard_e96': r_trim_e96,
        'actual': r_actual,
        'error_percent': (r_actual - r_target) / r_target * 100.0
    }

def calc_series_trim(r_current, r_target):
    """
    Calculate the series trim resistor required to raise r_current to r_target.
    Returns (r_trim_ideal, r_trim_e96, actual_result_r) or None if target <= current.
    """
    if r_target <= r_current or r_target <= 0 or r_current <= 0:
        return None
    r_trim_ideal = r_target - r_current
    r_trim_e96 = nearest_e96(r_trim_ideal)
    r_actual = r_current + r_trim_e96
    return {
        'ideal': r_trim_ideal,
        'standard_e96': r_trim_e96,
        'actual': r_actual,
        'error_percent': (r_actual - r_target) / r_target * 100.0
    }

