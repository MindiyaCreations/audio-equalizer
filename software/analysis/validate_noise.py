"""
validate_noise.py
Takes the smoothed average chunk profile for CH1, CH2, CH3, CH4.
Converts the x-axis to time (in milliseconds).
Highlights the first 1ms and last 1ms in red/magenta as "Noise" to validate before removing.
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
fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=False)
fig.suptitle("Noise Validation: First/Last 1ms of Smoothed Average Chunk", fontsize=16, fontweight="bold")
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
    
    # Noise durations (seconds)
    start_noise_duration = 0.002  # 2 ms
    end_noise_duration   = 0.001  # 1 ms
    
    # Create masks
    start_noise_mask = time_array <= start_noise_duration
    end_noise_mask = time_array >= (chunk_time_s - end_noise_duration)
    signal_mask = ~(start_noise_mask | end_noise_mask)
    
    # Plot
    ax = axes[i]
    # Plot entire smoothed line faintly
    ax.plot(time_array * 1000, smoothed_segment, color="grey", linewidth=0.5, alpha=0.5)
    
    # Highlight start noise (red)
    ax.plot(time_array[start_noise_mask] * 1000, smoothed_segment[start_noise_mask], color="red", linewidth=2.5, label="Start Noise (2ms)")
    # Highlight main signal
    ax.plot(time_array[signal_mask] * 1000, smoothed_segment[signal_mask], color=ch_colors[ch], linewidth=2.0, label="Main Signal (Chirp)")
    # Highlight end noise (magenta)
    ax.plot(time_array[end_noise_mask] * 1000, smoothed_segment[end_noise_mask], color="magenta", linewidth=2.5, label="End Noise (1ms)")
    
    ax.axvline(start_noise_duration * 1000, color='k', linestyle='--', alpha=0.5)
    ax.axvline((chunk_time_s * 1000) - 1.0, color='k', linestyle='--', alpha=0.5)
    
    ax.set_title(f"Channel {ch} Smoothed Profile (Total chunk time: {chunk_time_s:.4f} s)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean |Value|", fontsize=10)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    # Set ylim up to max of smoothed signal + 10% padding
    ax.set_ylim(0, max(smoothed_segment) * 1.1)

axes[-1].set_xlabel("Time (ms)", fontsize=11)
plt.tight_layout()
plt.savefig("validate_noise.png", dpi=150, bbox_inches="tight")
print("\nSaved validate_noise.png")
plt.show()
