"""
Multiple Feedback (MFB) Audio Filter Theoretical Model and Calibration Advisor.
Models cascaded 2nd-order High-Pass (HPF) and 2nd-order Low-Pass (LPF) stages.
"""

import math
import numpy as np
from e_series import (
    E12_CAPS, E96_RESISTORS, nearest_e96, nearest_e24, nearest_e12_cap,
    format_resistance, format_capacitance, calc_parallel_trim, calc_series_trim,
    R_MIN, R_MAX
)

# Presets from the Analog Project: 5-Band Audio Spectrum Analyzer
# In LPF:
#   r1: Input resistor (from Vin to node Vx)
#   r3: Node feedback resistor (from Vout to node Vx, r1=r3 for unity gain)
#   r2: Series resistor (from node Vx to inverting input V-)
FILTER_PRESETS = {
    "CH1 (20 Hz - 300 Hz)": {
        "name": "CH1 (Sub-bass / Low)",
        "fc_hp": 20.0,
        "fc_lp": 300.0,
        "hpf": {
            "c_hp": 180e-9,  # 3x 180 nF
            "r1": 21.0e3,    # 21 kΩ (ground shunt)
            "r2": 93.1e3,    # 93.1 kΩ (feedback)
        },
        "lpf": {
            "c1": 12.0e-9,   # 12 nF (ground shunt)
            "c2": 1.2e-9,    # 1.2 nF (feedback)
            "r1": 69.8e3,    # 69.8 kΩ (input)
            "r3": 69.8e3,    # 69.8 kΩ (node feedback)
            "r2": 280.0e3,   # 280 kΩ (series inverting)
        }
    },
    "CH2 (300 Hz - 1000 Hz)": {
        "name": "CH2 (Low-Mid / Bass)",
        "fc_hp": 300.0,
        "fc_lp": 1000.0,
        "hpf": {
            "c_hp": 12.0e-9,
            "r1": 21.0e3,
            "r2": 93.1e3,
        },
        "lpf": {
            "c1": 12.0e-9,
            "c2": 1.2e-9,
            "r1": 21.0e3,
            "r3": 21.0e3,
            "r2": 82.5e3,
        }
    },
    "CH3 (1000 Hz - 4000 Hz)": {
        "name": "CH3 (Midrange)",
        "fc_hp": 1000.0,
        "fc_lp": 4000.0,
        "hpf": {
            "c_hp": 1.2e-9,
            "r1": 61.9e3,
            "r2": 280.0e3,
        },
        "lpf": {
            "c1": 12.0e-9,
            "c2": 1.2e-9,
            "r1": 5.23e3,
            "r3": 5.23e3,
            "r2": 21.0e3,
        }
    },
    "CH4 (4000 Hz - 10000 Hz)": {
        "name": "CH4 (Upper-Mid / Presence)",
        "fc_hp": 4000.0,
        "fc_lp": 10000.0,
        "hpf": {
            "c_hp": 1.2e-9,
            "r1": 15.8e3,
            "r2": 69.8e3,
        },
        "lpf": {
            "c1": 12.0e-9,
            "c2": 120.0e-12, # 120 pF
            "r1": 1.91e3,
            "r3": 1.91e3,
            "r2": 93.1e3,
        }
    },
    "CH5 (10000 Hz - 20000 Hz)": {
        "name": "CH5 (High / Treble)",
        "fc_hp": 10000.0,
        "fc_lp": 20000.0,
        "hpf": {
            "c_hp": 120.0e-12, # 120 pF
            "r1": 61.9e3,
            "r2": 280.0e3,
        },
        "lpf": {
            "c1": 12.0e-9,
            "c2": 1.2e-9,
            "r1": 1.05e3,
            "r3": 1.05e3,
            "r2": 4.12e3,
        }
    }
}


def design_hpf(fc, preferred_c=None):
    """
    Design 2nd-order unity-gain Butterworth MFB High-Pass stage.
    Equal capacitors: C1 = C2 = C3 = C.
    Q = 1 / sqrt(2) ≈ 0.7071
    """
    if preferred_c is None:
        target_r = 30e3
        preferred_c = 1.0 / (3 * math.sqrt(2) * math.pi * fc * target_r)

    c_std = nearest_e12_cap(preferred_c)
    q = 1.0 / math.sqrt(2)

    r1_ideal = 1.0 / (2 * math.pi * fc * c_std * 3 * q)
    r2_ideal = (3 * q) / (2 * math.pi * fc * c_std)

    r1_std = nearest_e96(r1_ideal)
    r2_std = nearest_e96(r2_ideal)

    w0_act = 1.0 / (c_std * math.sqrt(r1_std * r2_std))
    fc_act = w0_act / (2 * math.pi)
    q_act = (1.0 / 3.0) * math.sqrt(r2_std / r1_std)

    return {
        "c_std": c_std,
        "r1_ideal": r1_ideal,
        "r2_ideal": r2_ideal,
        "r1_std": r1_std,
        "r2_std": r2_std,
        "fc_act": fc_act,
        "q_act": q_act,
        "fc_err_percent": (fc_act - fc) / fc * 100.0
    }


def design_lpf(fc, preferred_c2=None):
    """
    Design 2nd-order unity-gain Butterworth MFB Low-Pass stage.
    Uses C1 = 10 * C2 standard E12 ratio.
    """
    if preferred_c2 is None:
        target_r = 20e3
        preferred_c2 = 0.025 / (fc * target_r)

    c2_std = nearest_e12_cap(preferred_c2)
    c1_std = nearest_e12_cap(10 * c2_std)

    a, b, gain = math.sqrt(2), 1.0, 1.0
    disc = (a * c1_std) ** 2 - 4 * b * c1_std * c2_std * (1 + gain)
    if disc < 0:
        c1_std = nearest_e12_cap(12 * c2_std)
        disc = (a * c1_std) ** 2 - 4 * b * c1_std * c2_std * (1 + gain)

    denom = 4 * math.pi * fc * b * c1_std * c2_std
    r3_ideal = (a * c1_std - math.sqrt(max(0, disc))) / denom
    r1_ideal = r3_ideal / gain  # unity gain -> r1 = r3
    r2_ideal = 1.0 / (4 * math.pi ** 2 * fc ** 2 * c1_std * c2_std * r3_ideal * b)

    r1_std = nearest_e96(r1_ideal)
    r3_std = nearest_e96(r3_ideal)
    r2_std = nearest_e96(r2_ideal)

    w0_act = 1.0 / math.sqrt(r2_std * r3_std * c1_std * c2_std)
    fc_act = w0_act / (2 * math.pi)
    q_act = (math.sqrt(c1_std / c2_std) * r1_std * math.sqrt(r2_std * r3_std)) / (
        r2_std * r3_std + r1_std * r3_std + r1_std * r2_std
    )

    return {
        "c1_std": c1_std,
        "c2_std": c2_std,
        "r1_ideal": r1_ideal,
        "r2_ideal": r2_ideal,
        "r3_ideal": r3_ideal,
        "r1_std": r1_std,
        "r2_std": r2_std,
        "r3_std": r3_std,
        "fc_act": fc_act,
        "q_act": q_act,
        "fc_err_percent": (fc_act - fc) / fc * 100.0
    }


def compute_hpf_tf(freqs, c_hp, r1, r2):
    """Complex frequency response of 2nd-order MFB HPF."""
    s = 1j * 2 * np.pi * freqs
    w0 = 1.0 / (c_hp * np.sqrt(r1 * r2))
    q = (1.0 / 3.0) * np.sqrt(r2 / r1)
    denom = s**2 + (w0 / q) * s + w0**2
    num = - (s**2)
    return num / denom


def compute_lpf_tf(freqs, c1, c2, r1, r2, r3):
    """
    Complex frequency response of 2nd-order MFB LPF.
    r1: Input resistor (Vin to Vx)
    r3: Feedback resistor (Vx to Vout)
    r2: Series resistor (Vx to inverting input V-)
    At DC: H(0) = - r3 / r1. When r1 = r3, Gain = -1 (0 dB).
    """
    s = 1j * 2 * np.pi * freqs
    w0_sq = 1.0 / (r2 * r3 * c1 * c2)
    damping = (1.0 / c1) * (1.0 / r1 + 1.0 / r2 + 1.0 / r3)
    denom = s**2 + damping * s + w0_sq
    num = - 1.0 / (r1 * r2 * c1 * c2)
    return num / denom


def compute_cascade_tf(freqs, hpf_params, lpf_params):
    """
    Compute total cascaded response: H_total(f) = H_HP(f) * H_LP(f).
    Each inverting stage flips sign, giving positive passband gain (+1, 0 dB).
    """
    H_hp = compute_hpf_tf(freqs, hpf_params["c_hp"], hpf_params["r1"], hpf_params["r2"])
    H_lp = compute_lpf_tf(freqs, lpf_params["c1"], lpf_params["c2"],
                          lpf_params["r1"], lpf_params["r2"], lpf_params["r3"])
    H_total = H_hp * H_lp
    mag_db = 20 * np.log10(np.maximum(np.abs(H_total), 1e-12))
    phase_deg = np.rad2deg(np.unwrap(np.angle(H_total)))
    return H_total, mag_db, phase_deg


def find_bode_cutoffs(freqs, mag_db, target_hp=None, target_lp=None):
    """
    Extract -3 dB cutoffs, peak gain, and bandwidth from Bode magnitude response.
    Includes smart detection for direct loopback wires / all-pass connections.

    When target_hp and target_lp are provided (selected channel band):
    Restricts the passband peak search strictly within +/- 20% of the channel range:
        f_min = target_hp * 0.80
        f_max = target_lp * 1.20
    This ensures that 50 Hz mains hum, fan noise, or high-frequency artifacts
    outside the selected band will NEVER be falsely detected as the filter peak.
    """
    if freqs is None or mag_db is None or len(freqs) < 10:
        return None

    clean_mag = np.nan_to_num(mag_db, nan=-100.0, posinf=0.0, neginf=-100.0)
    clean_freqs = np.nan_to_num(freqs, nan=0.1, posinf=40000.0, neginf=0.1)

    # Check for wideband / direct loopback wire (flat passband across 250 Hz - 3500 Hz)
    mid_mask = (clean_freqs >= 250) & (clean_freqs <= 3500)
    is_wideband = False
    if np.sum(mid_mask) >= 5 and np.ptp(clean_mag[mid_mask]) < 7.0:
        peak_gain_raw = float(np.max(clean_mag))
        if peak_gain_raw - float(np.median(clean_mag[mid_mask])) < 6.0:
            is_wideband = True

    if is_wideband:
        plateau_gain = float(np.median(clean_mag[mid_mask]))
        ref_db = plateau_gain - 3.0103
        peak_idx = int(np.argmax(clean_mag))
        f_peak = float(clean_freqs[peak_idx])

        left_mask = (clean_freqs <= 250) & (clean_mag <= ref_db)
        fc_hp_meas = None
        if np.any(left_mask):
            idx = np.where(left_mask)[0][-1]
            if idx + 1 < len(clean_freqs):
                x1, x2 = float(clean_freqs[idx]), float(clean_freqs[idx + 1])
                y1, y2 = float(clean_mag[idx]), float(clean_mag[idx + 1])
                fc_hp_meas = float(x1 + (ref_db - y1) * (x2 - x1) / (y2 - y1)) if y2 != y1 else float(x1)

        right_mask = (clean_freqs >= 3500) & (clean_mag <= ref_db)
        fc_lp_meas = None
        if np.any(right_mask):
            idx = np.where(right_mask)[0][0]
            if idx > 0:
                x1, x2 = float(clean_freqs[idx - 1]), float(clean_freqs[idx])
                y1, y2 = float(clean_mag[idx - 1]), float(clean_mag[idx])
                fc_lp_meas = float(x1 + (ref_db - y1) * (x2 - x1) / (y2 - y1)) if y2 != y1 else float(x2)

        bw = (fc_lp_meas - fc_hp_meas) if (fc_hp_meas and fc_lp_meas and fc_lp_meas > fc_hp_meas) else None
        q_overall = (f_peak / bw) if (bw and bw > 0) else None

        return {
            "peak_gain_db": plateau_gain,
            "f_peak": f_peak,
            "fc_hp": fc_hp_meas,
            "fc_lp": fc_lp_meas,
            "bandwidth": bw,
            "q_overall": q_overall,
            "is_wideband": True
        }

    # Standard filter cutoff detection
    # Bound peak search within +/- 20% of the selected channel range
    search_indices = np.arange(len(clean_mag))
    if target_hp is not None and target_lp is not None and target_lp > target_hp:
        f_min = max(clean_freqs[0], float(target_hp) * 0.80)
        f_max = min(clean_freqs[-1], float(target_lp) * 1.20)
        in_band = (clean_freqs >= f_min) & (clean_freqs <= f_max)
        if np.any(in_band):
            search_indices = np.where(in_band)[0]

    peak_idx_local = int(np.argmax(clean_mag[search_indices]))
    peak_idx = int(search_indices[peak_idx_local])
    peak_gain = float(clean_mag[peak_idx])
    f_peak = float(clean_freqs[peak_idx])
    ref_db = peak_gain - 3.0103  # -3 dB point

    # Lower crossing (-3 dB HPF cutoff)
    fc_hp_meas = None
    left_mask = (clean_freqs[:peak_idx] <= f_peak) & (clean_mag[:peak_idx] <= ref_db)
    if np.any(left_mask):
        idx_below = np.where(left_mask)[0][-1]
        if idx_below + 1 < len(clean_freqs):
            x1, x2 = float(clean_freqs[idx_below]), float(clean_freqs[idx_below + 1])
            y1, y2 = float(clean_mag[idx_below]), float(clean_mag[idx_below + 1])
            if y2 != y1:
                fc_hp_meas = float(x1 + (ref_db - y1) * (x2 - x1) / (y2 - y1))

    # Upper crossing (-3 dB LPF cutoff)
    fc_lp_meas = None
    right_mask = (clean_freqs[peak_idx:] >= f_peak) & (clean_mag[peak_idx:] <= ref_db)
    if np.any(right_mask):
        idx_rel = np.where(right_mask)[0][0]
        idx_above = peak_idx + idx_rel
        if idx_above > 0:
            x1, x2 = float(clean_freqs[idx_above - 1]), float(clean_freqs[idx_above])
            y1, y2 = float(clean_mag[idx_above - 1]), float(clean_mag[idx_above])
            if y2 != y1:
                fc_lp_meas = float(x1 + (ref_db - y1) * (x2 - x1) / (y2 - y1))

    bw = (fc_lp_meas - fc_hp_meas) if (fc_hp_meas and fc_lp_meas and fc_lp_meas > fc_hp_meas) else None
    q_overall = (f_peak / bw) if (bw and bw > 0) else None

    return {
        "peak_gain_db": peak_gain,
        "f_peak": f_peak,
        "fc_hp": fc_hp_meas,
        "fc_lp": fc_lp_meas,
        "bandwidth": bw,
        "q_overall": q_overall,
        "is_wideband": False
    }


def analyze_resistor_calibration(target_fc_hp, target_fc_lp,
                                 meas_fc_hp, meas_fc_lp,
                                 curr_hpf, curr_lpf):
    """
    Generate actionable calibration advice and exact resistor recommendations.
    Guides the user on which exact resistors to replace or trim.
    """
    advice = {
        "hpf": {},
        "lpf": {},
        "instructions": []
    }

    if meas_fc_hp is not None and meas_fc_lp is not None and (meas_fc_lp / meas_fc_hp > 30):
        advice["instructions"].append(
            f"[!] NOTICE: Wideband flat response detected (~{meas_fc_hp:.0f} Hz to {meas_fc_lp:.0f} Hz).\n"
            "You appear to have a direct wire / loopback cable connected rather than your MFB filter board.\n"
            "* If calibrating sound card baseline: Click the blue 'Calibrate Loopback (Flat Baseline)' button.\n"
            "* If measuring your filter: Disconnect the loopback cable and connect to your filter board (Input Vin & Output Vout)."
        )

    # ==========================
    # HPF STAGE CALIBRATION
    # ==========================
    if meas_fc_hp is not None and meas_fc_hp > 0:
        err_hp = (meas_fc_hp - target_fc_hp) / target_fc_hp * 100.0
        scale_hp = meas_fc_hp / target_fc_hp
        r1_curr = curr_hpf["r1"]
        r2_curr = curr_hpf["r2"]

        r1_target = r1_curr * scale_hp
        r2_target = r2_curr * scale_hp

        r1_e96 = nearest_e96(r1_target)
        r2_e96 = nearest_e96(r2_target)

        p_trim1 = calc_parallel_trim(r1_curr, r1_target)
        s_trim1 = calc_series_trim(r1_curr, r1_target)
        p_trim2 = calc_parallel_trim(r2_curr, r2_target)
        s_trim2 = calc_series_trim(r2_curr, r2_target)

        # Single resistor trim option (R1 ground shunt)
        r1_solo_target = r1_curr * (scale_hp ** 2)
        r1_solo_e96 = nearest_e96(r1_solo_target)
        r1_solo_p = calc_parallel_trim(r1_curr, r1_solo_target)
        r1_solo_s = calc_series_trim(r1_curr, r1_solo_target)

        advice["hpf"] = {
            "target_fc": target_fc_hp,
            "meas_fc": meas_fc_hp,
            "err_percent": err_hp,
            "scale_factor": scale_hp,
            "r1": {
                "designator": "R_HP1 (Ground Shunt)",
                "current": r1_curr,
                "ideal": r1_target,
                "e96": r1_e96,
                "parallel_trim": p_trim1,
                "series_trim": s_trim1
            },
            "r2": {
                "designator": "R_HP2 (OpAmp Feedback)",
                "current": r2_curr,
                "ideal": r2_target,
                "e96": r2_e96,
                "parallel_trim": p_trim2,
                "series_trim": s_trim2
            },
            "single_r_trim": {
                "resistor": "R_HP1",
                "ideal": r1_solo_target,
                "e96": r1_solo_e96,
                "parallel_trim": r1_solo_p,
                "series_trim": r1_solo_s
            }
        }

        if abs(err_hp) < 1.0:
            advice["instructions"].append(
                f"[OK] HPF Cutoff ({meas_fc_hp:.1f} Hz) is calibrated within 1% of target ({target_fc_hp:.1f} Hz). No resistor change required."
            )
        elif err_hp > 0:
            msg = (
                f"[+] HPF Cutoff is {meas_fc_hp:.1f} Hz ({err_hp:+.1f}% HIGHER than target {target_fc_hp:.1f} Hz).\n"
                f"  -> Resistance is currently TOO LOW and must be INCREASED by {abs(err_hp):.1f}%.\n"
                f"  * Recommended Fix (Best Q): Replace R_HP1 ({format_resistance(r1_curr)}) with {format_resistance(r1_e96)} "
                f"AND R_HP2 ({format_resistance(r2_curr)}) with {format_resistance(r2_e96)}.\n"
                f"  * Quick Workbench Fix (No desoldering): Add {format_resistance(s_trim1['ideal'])} (E96: {format_resistance(s_trim1['standard_e96'])}) in series with R_HP1."
            )
            advice["instructions"].append(msg)
        else:
            p_val_str = format_resistance(p_trim1['standard_e96']) if p_trim1 else "N/A"
            msg = (
                f"[-] HPF Cutoff is {meas_fc_hp:.1f} Hz ({err_hp:+.1f}% LOWER than target {target_fc_hp:.1f} Hz).\n"
                f"  -> Resistance is currently TOO HIGH and must be DECREASED by {abs(err_hp):.1f}%.\n"
                f"  * Recommended Fix (Best Q): Replace R_HP1 ({format_resistance(r1_curr)}) with {format_resistance(r1_e96)} "
                f"AND R_HP2 ({format_resistance(r2_curr)}) with {format_resistance(r2_e96)}.\n"
                f"  * Quick Parallel Trim (No desoldering): Solder a {p_val_str} resistor in parallel across R_HP1 ({format_resistance(r1_curr)})."
            )
            advice["instructions"].append(msg)

    # ==========================
    # LPF STAGE CALIBRATION
    # ==========================
    if meas_fc_lp is not None and meas_fc_lp > 0:
        err_lp = (meas_fc_lp - target_fc_lp) / target_fc_lp * 100.0
        scale_lp = meas_fc_lp / target_fc_lp
        r1_curr = curr_lpf["r1"]
        r3_curr = curr_lpf["r3"]
        r2_curr = curr_lpf["r2"]

        # Option A: Symmetrical scaling of all resistors
        r1_target = r1_curr * scale_lp
        r3_target = r3_curr * scale_lp
        r2_target = r2_curr * scale_lp

        r1_e96 = nearest_e96(r1_target)
        r3_e96 = nearest_e96(r3_target)
        r2_e96 = nearest_e96(r2_target)

        # Option B: Single resistor trim on R2 (Series resistor to inverting input)
        # Note: In MFB LPF, trimming R2 shifts fc with ZERO change to DC passband gain!
        r2_solo_target = r2_curr * (scale_lp ** 2)
        r2_solo_e96 = nearest_e96(r2_solo_target)
        r2_solo_p = calc_parallel_trim(r2_curr, r2_solo_target)
        r2_solo_s = calc_series_trim(r2_curr, r2_solo_target)

        # Trims for R1, R2, R3 (Symmetric retune)
        p_trim1 = calc_parallel_trim(r1_curr, r1_target)
        s_trim1 = calc_series_trim(r1_curr, r1_target)
        p_trim2 = calc_parallel_trim(r2_curr, r2_target)
        s_trim2 = calc_series_trim(r2_curr, r2_target)
        p_trim3 = calc_parallel_trim(r3_curr, r3_target)
        s_trim3 = calc_series_trim(r3_curr, r3_target)

        advice["lpf"] = {
            "target_fc": target_fc_lp,
            "meas_fc": meas_fc_lp,
            "err_percent": err_lp,
            "scale_factor": scale_lp,
            "r1": {
                "designator": "R_LP1 (Input Resistor)",
                "current": r1_curr,
                "ideal": r1_target,
                "e96": r1_e96,
                "parallel_trim": p_trim1,
                "series_trim": s_trim1
            },
            "r3": {
                "designator": "R_LP3 (Node Feedback)",
                "current": r3_curr,
                "ideal": r3_target,
                "e96": r3_e96,
                "parallel_trim": p_trim3,
                "series_trim": s_trim3
            },
            "r2": {
                "designator": "R_LP2 (Series Inverting)",
                "current": r2_curr,
                "ideal": r2_target,
                "e96": r2_e96,
                "parallel_trim": p_trim2,
                "series_trim": s_trim2
            },
            "single_r2_trim": {
                "resistor": "R_LP2",
                "ideal": r2_solo_target,
                "e96": r2_solo_e96,
                "parallel_trim": r2_solo_p,
                "series_trim": r2_solo_s
            }
        }

        if abs(err_lp) < 1.0:
            advice["instructions"].append(
                f"[OK] LPF Cutoff ({meas_fc_lp:.1f} Hz) is calibrated within 1% of target ({target_fc_lp:.1f} Hz). No resistor change required."
            )
        elif err_lp > 0:
            s_val_str = format_resistance(r2_solo_s['standard_e96']) if r2_solo_s else "N/A"
            msg = (
                f"[+] LPF Cutoff is {meas_fc_lp:.1f} Hz ({err_lp:+.1f}% HIGHER than target {target_fc_lp:.1f} Hz).\n"
                f"  -> Resistance is currently TOO LOW and must be INCREASED by {abs(err_lp):.1f}%.\n"
                f"  * Quickest Fix (Single Resistor Trim on R_LP2, Zero Gain Change):\n"
                f"      Increase R_LP2 from {format_resistance(r2_curr)} to {format_resistance(r2_solo_e96)} "
                f"(or add {s_val_str} in series with R_LP2).\n"
                f"  * Full Retune (Preserves Exact Q & Ratio):\n"
                f"      Replace R_LP1 & R_LP3 ({format_resistance(r1_curr)}) with {format_resistance(r1_e96)} "
                f"AND R_LP2 ({format_resistance(r2_curr)}) with {format_resistance(r2_e96)}."
            )
            advice["instructions"].append(msg)
        else:
            p_val_str = format_resistance(r2_solo_p['standard_e96']) if r2_solo_p else "N/A"
            msg = (
                f"[-] LPF Cutoff is {meas_fc_lp:.1f} Hz ({err_lp:+.1f}% LOWER than target {target_fc_lp:.1f} Hz).\n"
                f"  -> Resistance is currently TOO HIGH and must be DECREASED by {abs(err_lp):.1f}%.\n"
                f"  * Quickest Fix (Single Resistor Parallel Trim, No Desoldering):\n"
                f"      Solder a {p_val_str} resistor in parallel across R_LP2 ({format_resistance(r2_curr)}).\n"
                f"  * Full Retune:\n"
                f"      Replace R_LP1 & R_LP3 with {format_resistance(r1_e96)} AND R_LP2 with {format_resistance(r2_e96)}."
            )
            advice["instructions"].append(msg)

    if not advice["instructions"]:
        advice["instructions"].append(
            "⚠️ Notice: Cutoff frequencies (-3 dB) could not be detected from the current sweep.\n\n"
            "Quick troubleshooting:\n"
            "1. Verify audio loop wiring: Sound Card Out -> Filter Board In, Filter Board Out -> Sound Card Mic In.\n"
            "2. Ensure the microphone input level in Windows Sound Settings is around 70-80% (not muted).\n"
            "3. If using potentiometers, ensure their wipers are not turned all the way to 0 Ω or open circuit."
        )

    return advice


def analyze_potentiometer_tuning(target_hp, target_lp, meas_hp, meas_lp, curr_hpf, curr_lpf,
                                 hp_pot_name="R_HP1", lp_pot_name="R_LP2",
                                 hp_pot_turns=25, lp_pot_turns=25,
                                 hp_pot_max=50e3, lp_pot_max=100e3):
    """
    Computes precise potentiometer / trimpot dial-in guidance:
    - Target resistance value to set with a multimeter
    - Resistance delta (ΔR)
    - Direction to turn (Clockwise / Counter-Clockwise)
    - Estimated number of turns for multi-turn trimpots (e.g. 3296W 25-turn)
    - Multimeter probe instructions
    """
    pot_advice = {
        "hpf": {},
        "lpf": {},
        "summary": []
    }

    # ==========================
    # HPF POTENTIOMETER TUNING
    # ==========================
    if meas_hp is not None and meas_hp > 0:
        err_hp = (meas_hp - target_hp) / target_hp * 100.0
        scale_hp = meas_hp / target_hp
        
        # When only R_HP1 is a trimpot: fc ~ 1/sqrt(R_HP1)
        r1_curr = curr_hpf["r1"]
        r1_target = r1_curr * (scale_hp ** 2)
        delta_r1 = r1_target - r1_curr

        if abs(err_hp) <= 1.0:
            dir_hp = "IN TUNE"
            turns_hp = 0.0
            act_hp = f"Target cutoff reached ({meas_hp:.1f} Hz). Lock potentiometer screw."
        elif delta_r1 > 0:
            # Resistance needs to increase -> Turn Clockwise (CW)
            dir_hp = "CLOCKWISE (+CW)"
            turns_hp = (delta_r1 / hp_pot_max) * hp_pot_turns if hp_pot_max > 0 else 0
            act_hp = f"Turn {dir_hp} to INCREASE resistance from {format_resistance(r1_curr)} to {format_resistance(r1_target)} (+{format_resistance(delta_r1)})."
        else:
            # Resistance needs to decrease -> Turn Counter-Clockwise (CCW)
            dir_hp = "COUNTER-CLOCKWISE (–CCW)"
            turns_hp = (abs(delta_r1) / hp_pot_max) * hp_pot_turns if hp_pot_max > 0 else 0
            act_hp = f"Turn {dir_hp} to DECREASE resistance from {format_resistance(r1_curr)} to {format_resistance(r1_target)} (–{format_resistance(abs(delta_r1))})."

        pot_advice["hpf"] = {
            "pot_name": hp_pot_name,
            "target_fc": target_hp,
            "meas_fc": meas_hp,
            "err_percent": err_hp,
            "current_r": r1_curr,
            "target_r": r1_target,
            "delta_r": delta_r1,
            "direction": dir_hp,
            "est_turns": round(turns_hp, 2),
            "action": act_hp,
            "dmm_instructions": (
                f"1. Power off board.\n"
                f"2. Connect Digital Multimeter (DMM in Ω mode) across HPF Potentiometer wiper and terminal.\n"
                f"3. Adjust screwdriver until DMM displays {format_resistance(r1_target)}.\n"
                f"4. Power on and verify on live sweep."
            )
        }
        pot_advice["summary"].append(f"• HPF Potentiometer ({hp_pot_name}): {act_hp} [Approx {turns_hp:.1f} turns]")

    # ==========================
    # LPF POTENTIOMETER TUNING
    # ==========================
    if meas_lp is not None and meas_lp > 0:
        err_lp = (meas_lp - target_lp) / target_lp * 100.0
        scale_lp = meas_lp / target_lp
        
        # When R_LP2 (inverting input series resistor) is a trimpot:
        # fc ~ 1/sqrt(R_LP2), leaves DC gain unchanged!
        r2_curr = curr_lpf["r2"]
        r2_target = r2_curr * (scale_lp ** 2)
        delta_r2 = r2_target - r2_curr

        if abs(err_lp) <= 1.0:
            dir_lp = "IN TUNE"
            turns_lp = 0.0
            act_lp = f"Target cutoff reached ({meas_lp:.1f} Hz). Lock potentiometer screw."
        elif delta_r2 > 0:
            dir_lp = "CLOCKWISE (+CW)"
            turns_lp = (delta_r2 / lp_pot_max) * lp_pot_turns if lp_pot_max > 0 else 0
            act_lp = f"Turn {dir_lp} to INCREASE resistance from {format_resistance(r2_curr)} to {format_resistance(r2_target)} (+{format_resistance(delta_r2)})."
        else:
            dir_lp = "COUNTER-CLOCKWISE (–CCW)"
            turns_lp = (abs(delta_r2) / lp_pot_max) * lp_pot_turns if lp_pot_max > 0 else 0
            act_lp = f"Turn {dir_lp} to DECREASE resistance from {format_resistance(r2_curr)} to {format_resistance(r2_target)} (–{format_resistance(abs(delta_r2))})."

        pot_advice["lpf"] = {
            "pot_name": lp_pot_name,
            "target_fc": target_lp,
            "meas_fc": meas_lp,
            "err_percent": err_lp,
            "current_r": r2_curr,
            "target_r": r2_target,
            "delta_r": delta_r2,
            "direction": dir_lp,
            "est_turns": round(turns_lp, 2),
            "action": act_lp,
            "dmm_instructions": (
                f"1. Power off board.\n"
                f"2. Connect Digital Multimeter across LPF Potentiometer wiper and terminal.\n"
                f"3. Adjust screwdriver until DMM displays {format_resistance(r2_target)}.\n"
                f"4. Power on and verify on live sweep."
            )
        }
        pot_advice["summary"].append(f"• LPF Potentiometer ({lp_pot_name}): {act_lp} [Approx {turns_lp:.1f} turns]")

    return pot_advice
