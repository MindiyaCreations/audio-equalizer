"""
Audio Engine for USB Sound Card Signal Generation, Response Acquisition,
and Frequency Response (Bode Plot) Measurement.
Supports Exponential Sine Sweeps (Chirp), Stepped Sine, Loopback Calibration,
and a realistic Hardware Simulation Mode.
"""

import math
import time
import numpy as np
import scipy.signal as signal
from PyQt5.QtCore import QThread, pyqtSignal

# Import sounddevice with fallback
try:
    import sounddevice as sd
    SD_AVAILABLE = True
except Exception:
    SD_AVAILABLE = False


def get_audio_devices():
    """
    List input and output devices. Auto-identifies likely USB sound cards.
    """
    if not SD_AVAILABLE:
        return {"inputs": [], "outputs": [], "default_in": None, "default_out": None}

    inputs = []
    outputs = []
    default_in = None
    default_out = None

    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_in_idx = sd.default.device[0]
        default_out_idx = sd.default.device[1]

        for i, d in enumerate(devices):
            name = d["name"]
            hostapi_idx = d["hostapi"]
            api_name = hostapis[hostapi_idx]["name"] if hostapi_idx < len(hostapis) else ""
            is_usb = "usb" in name.lower() or "sound card" in name.lower() or "audio codec" in name.lower()

            if d["max_input_channels"] > 0:
                item = {
                    "index": i,
                    "name": name,
                    "api": api_name,
                    "channels": d["max_input_channels"],
                    "default_sr": int(d["default_samplerate"]),
                    "is_usb": is_usb
                }
                inputs.append(item)
                if is_usb and default_in is None:
                    default_in = i

            if d["max_output_channels"] > 0:
                item = {
                    "index": i,
                    "name": name,
                    "api": api_name,
                    "channels": d["max_output_channels"],
                    "default_sr": int(d["default_samplerate"]),
                    "is_usb": is_usb
                }
                outputs.append(item)
                if is_usb and default_out is None:
                    default_out = i

        if default_in is None and default_in_idx is not None and default_in_idx >= 0:
            default_in = default_in_idx
        elif default_in is None and len(inputs) > 0:
            default_in = inputs[0]["index"]

        if default_out is None and default_out_idx is not None and default_out_idx >= 0:
            default_out = default_out_idx
        elif default_out is None and len(outputs) > 0:
            default_out = outputs[0]["index"]

    except Exception as e:
        print(f"Error querying audio devices: {e}")

    return {
        "inputs": inputs,
        "outputs": outputs,
        "default_in": default_in,
        "default_out": default_out
    }


def get_supported_sample_rates(device_in=None, device_out=None):
    """Detect supported sampling rates for selected devices."""
    candidates = [44100, 48000, 96000, 192000]
    supported = []
    if not SD_AVAILABLE:
        return candidates

    for sr in candidates:
        try:
            if device_out is not None:
                sd.check_output_settings(device=device_out, samplerate=sr, channels=1)
            if device_in is not None:
                sd.check_input_settings(device=device_in, samplerate=sr, channels=1)
            supported.append(sr)
        except Exception:
            pass

    return supported if supported else [48000]


def generate_log_chirp(f_start, f_stop, duration, sample_rate, amplitude=0.5):
    """
    Generate logarithmic (exponential) sine sweep with smooth fade-in and fade-out.
    """
    t = np.linspace(0, duration, int(duration * sample_rate), endpoint=False)
    # Frequency trajectory: f(t) = f1 * (f2 / f1) ** (t / T)
    # Phase phi(t) = 2*pi * f1 * T / ln(f2/f1) * ((f2/f1)**(t/T) - 1)
    k = (f_stop / f_start)
    phi = 2.0 * np.pi * f_start * duration / np.log(k) * (np.power(k, t / duration) - 1.0)
    chirp = amplitude * np.sin(phi)

    # 5% Hann window fade in and out to prevent click transients
    fade_len = int(0.05 * len(chirp))
    if fade_len > 0:
        window = np.hanning(2 * fade_len)
        chirp[:fade_len] *= window[:fade_len]
        chirp[-fade_len:] *= window[fade_len:]

    return chirp, t


class MeasurementWorker(QThread):
    """
    Background worker thread to perform audio sweep without freezing GUI.
    """
    sig_progress = pyqtSignal(int, str)
    sig_point = pyqtSignal(float, float, float)  # freq, mag_db, phase_deg
    sig_finished = pyqtSignal(dict)
    sig_error = pyqtSignal(str)
    sig_level = pyqtSignal(float)  # input peak level in dBFS

    def __init__(self, mode="chirp",
                 input_device=None, output_device=None,
                 f_start=0.1, f_stop=40000.0, num_points=60,
                 sample_rate=48000, amplitude=0.3,
                 duration=2.5, is_loopback_cal=False,
                 cal_data=None, is_simulation=False,
                 sim_filter_params=None, continuous=False):
        super().__init__()
        self.mode = mode
        self.input_device = input_device
        self.output_device = output_device
        self.f_start = max(0.1, float(f_start))
        # Sound card Nyquist limit (0.48 * sample_rate allows full bandwidth access up to 46 kHz on 96 kHz SR)
        max_possible_f = 0.48 * sample_rate
        self.f_stop = min(float(f_stop), max_possible_f)
        self.num_points = int(num_points)
        self.sample_rate = int(sample_rate)
        self.amplitude = max(0.01, min(1.0, float(amplitude)))
        self.duration = float(duration)
        self.is_loopback_cal = bool(is_loopback_cal)
        self.cal_data = cal_data  # dict with "freqs", "mag_db"
        self.is_simulation = bool(is_simulation)
        self.sim_filter_params = sim_filter_params
        self.continuous = bool(continuous)
        self._is_aborted = False

    def abort(self):
        self._is_aborted = True

    def run(self):
        try:
            while not self._is_aborted:
                if self.is_simulation or not SD_AVAILABLE:
                    self._run_simulation()
                elif self.mode == "chirp":
                    self._run_chirp()
                else:
                    self._run_stepped_sine()

                if not self.continuous or self._is_aborted:
                    break
                time.sleep(0.3)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.sig_error.emit(str(e))

    def _run_chirp(self):
        self.sig_progress.emit(5, "Generating logarithmic chirp...")
        f1 = self.f_start
        sr = self.sample_rate

        # Oversweep stimulus by +8 kHz guard band to absorb chirp end-taper transients and edge leakage
        # Acquires data up to 48 kHz (when f_stop = 40 kHz) and cleanly truncates the top 8 kHz
        oversweep_hz = 8000.0
        max_sr_f = 0.5 * sr
        f_stim_stop = min(self.f_stop + oversweep_hz, max_sr_f)
        if f_stim_stop < self.f_stop:
            f_stim_stop = min(self.f_stop, max_sr_f)

        chirp_signal, _ = generate_log_chirp(f1, f_stim_stop, self.duration, sr, self.amplitude)

        # Prepend lead silence and append tail silence to capture sound card round-trip latency
        lead_samples = int(0.08 * sr)
        tail_samples = int(0.35 * sr)
        stimulus = np.concatenate([np.zeros(lead_samples), chirp_signal, np.zeros(tail_samples)])

        self.sig_progress.emit(20, "Sending stimulus & recording response...")
        if self._is_aborted:
            return

        try:
            # Play and record simultaneously
            recorded = sd.playrec(
                stimulus.astype(np.float32),
                samplerate=sr,
                channels=1,
                device=(self.input_device, self.output_device),
                dtype='float32'
            )
            # Monitor progress
            start_time = time.time()
            total_time = len(stimulus) / sr
            while time.time() - start_time < total_time:
                if self._is_aborted:
                    sd.stop()
                    return
                elapsed = time.time() - start_time
                pct = 20 + int(60 * (elapsed / total_time))
                self.sig_progress.emit(pct, f"Recording response... ({elapsed:.1f}s / {total_time:.1f}s)")
                time.sleep(0.08)

            sd.wait()
            rec = np.nan_to_num(recorded.flatten(), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
            rec = np.clip(rec, -1.0, 1.0)
        except Exception as err:
            self.sig_error.emit(f"Sound card I/O error: {err}")
            return

        # Check peak level
        peak = float(np.max(np.abs(rec))) if len(rec) > 0 else 0.0
        peak_db = 20.0 * np.log10(max(peak, 1e-6))
        self.sig_level.emit(peak_db)

        if peak < 1e-4 and not self.is_loopback_cal:
            self.sig_error.emit(
                f"No audio signal detected (peak = {peak_db:.1f} dBFS). "
                "Check USB cable, 3.5mm jack connections, and input volume."
            )
            return

        self.sig_progress.emit(85, "Aligning response & computing transfer function...")

        # Cross-correlation time alignment: eliminates round-trip buffer latency and comb ripples
        chirp_clean = chirp_signal.astype(np.float64)
        corr = signal.correlate(rec, chirp_clean, mode='valid')
        best_offset = int(np.argmax(np.abs(corr)))

        rec_slice = rec[best_offset : best_offset + len(chirp_clean)]
        if len(rec_slice) < len(chirp_clean):
            rec_slice = np.pad(rec_slice, (0, len(chirp_clean) - len(rec_slice)), mode='constant')

        stim_slice = chirp_clean

        # Deconvolution via Transfer Function Estimation H(f) = S_yx(f) / S_xx(f)
        nperseg = min(32768, len(stim_slice))
        freqs, Pxx = signal.csd(stim_slice, stim_slice, fs=sr, nperseg=nperseg)
        _, Pyx = signal.csd(stim_slice, rec_slice, fs=sr, nperseg=nperseg)

        Pxx = np.nan_to_num(Pxx, nan=1e-12, posinf=1e-12, neginf=1e-12)
        Pyx = np.nan_to_num(Pyx, nan=0.0, posinf=0.0, neginf=0.0)

        # Filter transfer function
        H = Pyx / np.maximum(Pxx, 1e-12)
        H = np.nan_to_num(H, nan=1e-6, posinf=1e-6, neginf=1e-6)

        # Keep valid range starting from 0.0 Hz (including DC bin) up to f_stim_stop
        # to ensure seamless interpolation down to 0.1 Hz without edge truncation
        valid = (freqs >= 0.0) & (freqs <= f_stim_stop)
        freqs_out = freqs[valid].astype(np.float64)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(H[valid]), 1e-6))
        phase_deg = np.rad2deg(np.unwrap(np.angle(H[valid])))

        mag_db = np.nan_to_num(mag_db, nan=-100.0, posinf=0.0, neginf=-100.0).astype(np.float64)
        phase_deg = np.nan_to_num(phase_deg, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)

        # Truncate and remove the last 8 kHz oversweep buffer:
        # Resample strictly across [self.f_start, self.f_stop] on exact logarithmic grid
        num_pts = max(10, self.num_points)
        log_f = np.logspace(np.log10(self.f_start), np.log10(self.f_stop), num_pts)
        mag_db = np.interp(log_f, freqs_out, mag_db)
        phase_deg = np.interp(log_f, freqs_out, phase_deg)
        freqs_out = log_f

        # Apply loopback normalization if available and DUT mode
        if not self.is_loopback_cal and self.cal_data is not None:
            cal_interp = np.interp(freqs_out, self.cal_data["freqs"], self.cal_data["mag_db"])
            mag_db -= cal_interp
            mag_db = np.nan_to_num(mag_db, nan=-100.0, posinf=0.0, neginf=-100.0)

        # Despike and smooth to eliminate USB packet jitter and subtraction spikes
        if len(mag_db) >= 7:
            from scipy.signal import medfilt, savgol_filter
            mag_db = medfilt(mag_db, kernel_size=5)
            if len(mag_db) >= 15:
                w_len = min(11, len(mag_db) if len(mag_db) % 2 != 0 else len(mag_db) - 1)
                mag_db = savgol_filter(mag_db, window_length=w_len, polyorder=2)

        # 0 dB Peak Normalization: shift maximum magnitude to 0 dB
        if not self.is_loopback_cal:
            max_val = float(np.max(mag_db))
            if np.isfinite(max_val) and max_val > -85.0:
                mag_db = mag_db - max_val
                mag_db = np.nan_to_num(mag_db, nan=-100.0, posinf=0.0, neginf=-100.0)

        # Cleanly wrap phase to [-180, +180] degrees to prevent noise-floor phase runaway
        phase_deg = (phase_deg + 180.0) % 360.0 - 180.0

        self.sig_progress.emit(100, "Measurement complete!")
        result = {
            "mode": "chirp",
            "freqs": freqs_out,
            "mag_db": mag_db,
            "phase_deg": phase_deg,
            "peak_level_db": peak_db,
            "is_cal": self.is_loopback_cal
        }
        self.sig_finished.emit(result)

    def _run_stepped_sine(self):
        """
        Stepped sine tone sweep. Extremely robust, low-noise, and updates in real time!
        """
        sr = self.sample_rate
        f_list = np.logspace(np.log10(self.f_start), np.log10(self.f_stop), self.num_points)
        mag_results = []
        phase_results = []
        freq_results = []

        total_pts = len(f_list)
        for i, f in enumerate(f_list):
            if self._is_aborted:
                sd.stop()
                return

            pct = int((i / total_pts) * 95)
            self.sig_progress.emit(pct, f"Testing {f:.1f} Hz ({i+1}/{total_pts})...")

            # Duration: at least 3 cycles (1 cycle for sub-5 Hz), bounded between 40ms and 1500ms
            cycles = max(3, int(f * 0.08)) if f >= 5.0 else 1.0
            tone_dur = max(0.04, min(1.5, cycles / f))
            t = np.linspace(0, tone_dur, int(tone_dur * sr), endpoint=False, dtype=np.float64)
            tone = (self.amplitude * np.sin(2.0 * np.pi * f * t)).astype(np.float32)

            # Cosine envelope
            env_len = min(int(0.1 * len(tone)), int(0.01 * sr))
            if env_len > 0:
                tone[:env_len] *= np.linspace(0, 1, env_len, dtype=np.float32)
                tone[-env_len:] *= np.linspace(1, 0, env_len, dtype=np.float32)

            try:
                rec_raw = sd.playrec(tone, samplerate=sr, channels=1,
                                     device=(self.input_device, self.output_device),
                                     dtype='float32')
                sd.wait()
                rec = np.nan_to_num(rec_raw.flatten(), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
                rec = np.clip(rec, -1.0, 1.0)
            except Exception as err:
                self.sig_error.emit(f"Sound card I/O error at {f:.1f} Hz: {err}")
                return

            # Lock-in single-bin Fourier analysis over steady-state center window
            start_idx = int(0.3 * len(rec))
            end_idx = int(0.9 * len(rec))
            rec_win = rec[start_idx:end_idx]
            t_win = t[start_idx:end_idx]

            min_len = min(len(rec_win), len(t_win))
            if min_len == 0:
                freq_results.append(float(f))
                mag_results.append(-100.0)
                phase_results.append(0.0)
                continue

            rec_win = rec_win[:min_len]
            t_win = t_win[:min_len]

            cos_ref = np.cos(2.0 * np.pi * f * t_win)
            sin_ref = np.sin(2.0 * np.pi * f * t_win)

            I = (2.0 / min_len) * float(np.sum(rec_win * cos_ref))
            Q = (2.0 / min_len) * float(np.sum(rec_win * sin_ref))

            if np.isnan(I) or np.isinf(I):
                I = 0.0
            if np.isnan(Q) or np.isinf(Q):
                Q = 0.0

            v_out = float(np.hypot(I, Q))
            if np.isnan(v_out) or np.isinf(v_out):
                v_out = 1e-6

            db = float(20.0 * np.log10(max(v_out / self.amplitude, 1e-6)))
            ph = float(np.rad2deg(np.arctan2(Q, I)))

            if np.isnan(db) or np.isinf(db):
                db = -100.0
            if np.isnan(ph) or np.isinf(ph):
                ph = 0.0

            freq_results.append(float(f))
            mag_results.append(db)
            phase_results.append(ph)

            self.sig_point.emit(float(f), float(db), float(ph))

        # Loopback calibration normalization
        mag_arr = np.nan_to_num(np.array(mag_results, dtype=np.float64), nan=-100.0, posinf=0.0, neginf=-100.0)
        freq_arr = np.array(freq_results, dtype=np.float64)
        phase_arr = np.nan_to_num(np.array(phase_results, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        if not self.is_loopback_cal and self.cal_data is not None:
            cal_interp = np.interp(freq_arr, self.cal_data["freqs"], self.cal_data["mag_db"])
            mag_arr -= cal_interp
            mag_arr = np.nan_to_num(mag_arr, nan=-100.0, posinf=0.0, neginf=-100.0)

        # 0 dB Peak Normalization: shift maximum magnitude to 0 dB
        if not self.is_loopback_cal:
            max_val = float(np.max(mag_arr))
            if np.isfinite(max_val) and max_val > -85.0:
                mag_arr = mag_arr - max_val
                mag_arr = np.nan_to_num(mag_arr, nan=-100.0, posinf=0.0, neginf=-100.0)

        phase_arr = (phase_arr + 180.0) % 360.0 - 180.0

        self.sig_progress.emit(100, "Stepped sweep complete!")
        result = {
            "mode": "stepped",
            "freqs": freq_arr,
            "mag_db": mag_arr,
            "phase_deg": phase_arr,
            "is_cal": self.is_loopback_cal
        }
        self.sig_finished.emit(result)

    def _run_simulation(self):
        """
        Hardware Simulation Mode. Generates realistic filter responses
        with realistic component tolerances, opamp rolloff, and measurement noise.
        """
        from filter_model import compute_cascade_tf, FILTER_PRESETS

        self.sig_progress.emit(10, "Simulating circuit physics...")
        time.sleep(0.2)

        pts = max(10, self.num_points)
        freqs = np.logspace(np.log10(self.f_start), np.log10(self.f_stop), pts)

        # Retrieve simulation parameters
        if self.sim_filter_params:
            hpf_p = dict(self.sim_filter_params["hpf"])
            lpf_p = dict(self.sim_filter_params["lpf"])
            # Apply realistic component tolerances (e.g. +7% capacitor deviation on breadboard)
            tol_c_hp = self.sim_filter_params.get("tol_c_hp", 1.07)
            tol_c_lp = self.sim_filter_params.get("tol_c_lp", 0.94)
            hpf_p["c_hp"] *= tol_c_hp
            lpf_p["c1"] *= tol_c_lp
            lpf_p["c2"] *= tol_c_lp
        else:
            default_ch = FILTER_PRESETS["CH2 (300 Hz - 1000 Hz)"]
            hpf_p = dict(default_ch["hpf"])
            lpf_p = dict(default_ch["lpf"])
            hpf_p["c_hp"] *= 1.06  # 6% capacitor error
            lpf_p["c1"] *= 0.93

        for pct in range(20, 95, 25):
            if self._is_aborted:
                return
            self.sig_progress.emit(pct, f"Simulating analog signal propagation ({pct}%)...")
            time.sleep(0.15)

        _, mag_db, phase_deg = compute_cascade_tf(freqs, hpf_p, lpf_p)

        # Add realistic USB sound card noise floor and small measurement ripple
        noise = np.random.normal(0, 0.25, size=len(mag_db))
        # Sound card preamp high-frequency rolloff above 22kHz if 48kHz
        if self.sample_rate <= 48000:
            rolloff = -20 * np.log10(1 + (freqs / 22000.0) ** 6)
            mag_db += rolloff

        mag_db = np.maximum(mag_db + noise, -75.0)

        # 0 dB Peak Normalization: shift maximum magnitude to 0 dB
        max_val = float(np.max(mag_db))
        if np.isfinite(max_val) and max_val > -85.0:
            mag_db = mag_db - max_val
            mag_db = np.nan_to_num(mag_db, nan=-100.0, posinf=0.0, neginf=-100.0)

        self.sig_progress.emit(100, "Simulation complete!")
        result = {
            "mode": "simulation",
            "freqs": freqs,
            "mag_db": mag_db,
            "phase_deg": phase_deg,
            "peak_level_db": float(np.max(mag_db)),
            "is_cal": self.is_loopback_cal
        }
        self.sig_finished.emit(result)

