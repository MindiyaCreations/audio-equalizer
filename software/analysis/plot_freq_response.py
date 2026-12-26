"""
plot_freq_response.py
Processes the average chunk profile for CH1, CH2, CH3, CH4:
1. Removes the first 2ms and last 1ms of noise.
2. Maps the remaining time to frequency (linear chirp from 10Hz to 2000Hz).
3. Plots the smoothed amplitude vs frequency on a log-log scale.
"""
import matplotlib
matplotlib.use('TkAgg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.interpolate import interp1d

filepath = r"filter2.csv"
START_SAMPLE   = 50000
THRESHOLD      = 0.0
EXCLUDE_CHUNKS = {1, 2}

print("Loading data...")
with open(filepath, "r") as f:
    f.readline()
    line2 = f.readline().strip()

time_div = int(line2.split("Time_DIV:")[1].strip())
time_div_s = time_div / 1_000_000.0
total_time_s = time_div_s * 10

df = pd.read_csv(filepath, sep="\t", skiprows=3, names=["CH", "Index", "Value"], low_memory=False)
df["CH"]    = pd.to_numeric(df["CH"],    errors="coerce")
df["Index"] = pd.to_numeric(df["Index"], errors="coerce")
df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
df = df.dropna()
df["CH"]    = df["CH"].astype(int)
df["Index"] = df["Index"].astype(int)

def butter_lpf(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    nc  = cutoff / nyq
    if nc >= 1.0:
        return data
    b, a = butter(order, nc, btype="low", analog=False)
    return filtfilt(b, a, data)

# ── Step 1: Detect chunk boundaries from Channel 4 ───────────────────────────
print("Detecting boundaries from Channel 4...")
ch4_full = df[df["CH"] == 4].sort_values("Index").reset_index(drop=True)
fs_ch4   = len(ch4_full) / total_time_s
ch4_full["Filtered"] = butter_lpf(ch4_full["Value"].values, 500.0, fs_ch4)
ch4 = ch4_full[ch4_full["Index"] >= START_SAMPLE].reset_index(drop=True)

above  = (ch4["Filtered"].values >= THRESHOLD).astype(int)
edges  = np.diff(above, prepend=0, append=0)
starts = np.where(edges ==  1)[0]
ends   = np.where(edges == -1)[0]
chunk_sample_ranges = [(ch4["Index"].iloc[s], ch4["Index"].iloc[e - 1]) for s, e in zip(starts, ends)]

kept_ranges = [(chunk_sample_ranges[k], k+1) for k in range(len(chunk_sample_ranges)) if (k+1) not in EXCLUDE_CHUNKS]
merged_ranges = []
for j in range(0, len(kept_ranges) - 1, 2):
    (s1, e1), num1 = kept_ranges[j]
    (s2, e2), num2 = kept_ranges[j + 1]
    merged_ranges.append((s1, e2, num1, num2))
if len(kept_ranges) % 2 == 1:
    (s1, e1), num1 = kept_ranges[-1]
    merged_ranges.append((s1, e1, num1, num1))

# ── Step 2 & 3: Process CH1, CH2, CH3, CH4 and Plot ─────────────────────────
fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=True)
fig.suptitle("Frequency Response (10 Hz to 2 kHz) — Log/Log Scale", fontsize=16, fontweight="bold")
ch_colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728"}

for i, ch in enumerate([1, 2, 3, 4]):
    print(f"Processing Channel {ch}...")
    cdf = df[df["CH"] == ch].sort_values("Index").reset_index(drop=True)
    fs  = len(cdf) / total_time_s
    cutoff = 500.0 if ch == 4 else 30000.0
    cdf["Filtered"] = butter_lpf(cdf["Value"].values, cutoff, fs)
    cdf = cdf[cdf["Index"] >= START_SAMPLE].reset_index(drop=True)
    
    segments = []
    for (idx_s, idx_e, num1, num2) in merged_ranges:
        seg = cdf[(cdf["Index"] >= idx_s) & (cdf["Index"] <= idx_e)]["Filtered"].values
        if len(seg) > 0:
            segments.append(np.abs(seg))
            
    if not segments: continue
        
    min_len = min(len(s) for s in segments)
    resampled_segments = []
    for s in segments:
        x_old = np.linspace(0, 1, len(s))
        x_new = np.linspace(0, 1, min_len)
        f_interp = interp1d(x_old, s, kind="linear")
        resampled_segments.append(f_interp(x_new))
        
    avg_segment = np.mean(resampled_segments, axis=0)
    
    # 2% window for moving average
    window_size = max(1, int(min_len * 0.02))
    smoothed_segment = np.convolve(avg_segment, np.ones(window_size)/window_size, mode='same')
    
    # Calculate time array (seconds)
    chunk_time_s = min_len / fs
    time_array = np.linspace(0, chunk_time_s, min_len)
    
    # Remove noise
    start_noise_duration = 0.002  # 2 ms
    end_noise_duration   = 0.001  # 1 ms
    
    start_noise_mask = time_array <= start_noise_duration
    end_noise_mask = time_array >= (chunk_time_s - end_noise_duration)
    signal_mask = ~(start_noise_mask | end_noise_mask)
    
    sig_valid = smoothed_segment[signal_mask]
    raw_sig_valid = avg_segment[signal_mask]
    
    # Map remaining signal to frequency (10 Hz to 2 kHz)
    f_start = 10.0
    f_end = 2000.0
    freq_array = np.linspace(f_start, f_end, len(sig_valid))
    
    # Calculate dB: 10 * log10(signal / 1000)
    epsilon = 1e-12
    sig_db = 10 * np.log10((sig_valid + epsilon) / 1000.0)
    raw_sig_db = 10 * np.log10((raw_sig_valid + epsilon) / 1000.0)
    
    # Plot
    ax = axes[i]
    ax.plot(freq_array, raw_sig_db, color=ch_colors[ch], linewidth=0.5, alpha=0.4, label=f"CH {ch} (Raw)")
    ax.plot(freq_array, sig_db, color=ch_colors[ch], linewidth=2.0, label=f"CH {ch} (Smoothed)")
    
    if ch in [2, 3]:
        peak_db = np.max(sig_db)
        cutoff_db = peak_db - 3.0
        ax.axhline(cutoff_db, color="magenta", linestyle="--", linewidth=1.5, label=f"-3dB Cutoff ({cutoff_db:.2f} dB)")
    
    # Log scale for X-axis (Frequency), Linear scale for Y-axis (dB)
    ax.set_xscale("log")
    ax.set_xlim(f_start, f_end)
    
    ax.set_title(f"Channel {ch}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Amplitude (dB)", fontsize=10)
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)

axes[-1].set_xlabel("Frequency (Hz)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("freq_response.png", dpi=150, bbox_inches="tight")
print("\nSaved freq_response.png")
plt.show()
