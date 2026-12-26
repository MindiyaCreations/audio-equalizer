"""
average_chunks.py
For each channel (1, 2, 3):
  1. Extract the 9 merged segment pairs (Chunks 3+4, 5+6, ...).
  2. Take the absolute value of the signal in each segment.
  3. Interpolate all 9 segments to a common length.
  4. Average the 9 segments together to produce a single "average segment" profile.
  5. Plot the result.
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

chunk_sample_ranges = [
    (ch4["Index"].iloc[s], ch4["Index"].iloc[e - 1])
    for s, e in zip(starts, ends)
]

kept_ranges = [(chunk_sample_ranges[k], k+1) for k in range(len(chunk_sample_ranges)) if (k+1) not in EXCLUDE_CHUNKS]
merged_ranges = []
for j in range(0, len(kept_ranges) - 1, 2):
    (s1, e1), num1 = kept_ranges[j]
    (s2, e2), num2 = kept_ranges[j + 1]
    merged_ranges.append((s1, e2, num1, num2))
if len(kept_ranges) % 2 == 1:
    (s1, e1), num1 = kept_ranges[-1]
    merged_ranges.append((s1, e1, num1, num1))
print(f"Merged into {len(merged_ranges)} segment pairs")

# ── Step 2 & 3: Process CH1, CH2, CH3, CH4 and Plot ─────────────────────────
fig, axes = plt.subplots(4, 1, figsize=(14, 13), sharex=False)
fig.suptitle(f"Average of {len(merged_ranges)} Chunks (Absolute Value)", fontsize=16, fontweight="bold")
ch_colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728"}

for i, ch in enumerate([1, 2, 3, 4]):
    print(f"Processing Channel {ch}...")
    cdf = df[df["CH"] == ch].sort_values("Index").reset_index(drop=True)
    fs  = len(cdf) / total_time_s
    cutoff = 500.0 if ch == 4 else 30000.0
    cdf["Filtered"] = butter_lpf(cdf["Value"].values, cutoff, fs)
    cdf = cdf[cdf["Index"] >= START_SAMPLE].reset_index(drop=True)
    
    # Extract segments and take absolute value
    segments = []
    for (idx_s, idx_e, num1, num2) in merged_ranges:
        seg = cdf[(cdf["Index"] >= idx_s) & (cdf["Index"] <= idx_e)]["Filtered"].values
        if len(seg) > 0:
            segments.append(np.abs(seg))
            
    if not segments:
        continue
        
    # Interpolate to common length (minimum length)
    min_len = min(len(s) for s in segments)
    resampled_segments = []
    for s in segments:
        x_old = np.linspace(0, 1, len(s))
        x_new = np.linspace(0, 1, min_len)
        f_interp = interp1d(x_old, s, kind="linear")
        resampled_segments.append(f_interp(x_new))
        
    # Average across all 9 segments
    avg_segment = np.mean(resampled_segments, axis=0)
    
    # Apply moving average to reduce ripple
    window_size = max(1, int(min_len * 0.02))  # 2% of the chunk length
    smoothed_segment = np.convolve(avg_segment, np.ones(window_size)/window_size, mode='same')
    
    # Plot
    ax = axes[i]
    ax.plot(np.arange(min_len), avg_segment, color=ch_colors[ch], linewidth=0.5, alpha=0.3, label="Raw Average")
    ax.plot(np.arange(min_len), smoothed_segment, color=ch_colors[ch], linewidth=1.5, label=f"Smoothed (MA window={window_size})")
    ax.set_title(f"Channel {ch} Average Absolute Chunk Profile", fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean |Value|", fontsize=10)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 900)

axes[-1].set_xlabel("Sample within Chunk", fontsize=11)
plt.tight_layout()
plt.savefig("average_chunks.png", dpi=150, bbox_inches="tight")
print("\nSaved average_chunks.png")
plt.show()
