"""
ch4_combine.py
Removes Chunk 1 (partial start) and Chunk 20 (trailing noise),
then concatenates Chunks 2-19 into a single clean signal and plots it.
"""
import matplotlib
matplotlib.use('TkAgg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

filepath = r"filter2.csv"
START_SAMPLE = 50000
THRESHOLD = 0.0

# Chunks to EXCLUDE (1-indexed as shown in terminal output)
EXCLUDE_CHUNKS = {1, 2}

print("Loading data...")
with open(filepath, "r") as f:
    f.readline()
    line2 = f.readline().strip()

time_div = int(line2.split("Time_DIV:")[1].strip())
time_div_s = time_div / 1_000_000.0
total_time_s = time_div_s * 10

df = pd.read_csv(filepath, sep="\t", skiprows=3, names=["CH", "Index", "Value"], low_memory=False)
df["CH"] = pd.to_numeric(df["CH"], errors="coerce")
df["Index"] = pd.to_numeric(df["Index"], errors="coerce")
df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
df = df.dropna()
df["CH"] = df["CH"].astype(int)
df["Index"] = df["Index"].astype(int)

ch4 = df[df["CH"] == 4].sort_values("Index").reset_index(drop=True)
n_samples = len(ch4)
fs = n_samples / total_time_s

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    nc = cutoff / nyq
    if nc >= 1.0:
        return data
    b, a = butter(order, nc, btype="low", analog=False)
    return filtfilt(b, a, data)

ch4["Filtered"] = butter_lowpass_filter(ch4["Value"].values, 500.0, fs)
ch4 = ch4[ch4["Index"] >= START_SAMPLE].reset_index(drop=True)

# --- Detect chunks (continuous regions above threshold) ---
above = (ch4["Filtered"].values >= THRESHOLD).astype(int)
edges = np.diff(above, prepend=0, append=0)
starts = np.where(edges == 1)[0]
ends   = np.where(edges == -1)[0]
chunks = list(zip(starts, ends))

print(f"Total chunks detected: {len(chunks)}")
print(f"Excluding chunks: {sorted(EXCLUDE_CHUNKS)}")

# --- Keep only the desired chunks and concatenate ---
kept_segments = []
for k, (s, e) in enumerate(chunks):
    chunk_num = k + 1  # 1-indexed
    seg = ch4.iloc[s:e].copy()
    mean_val = seg["Filtered"].mean()
    if chunk_num in EXCLUDE_CHUNKS:
        print(f"  [SKIP] Chunk {chunk_num:2d}: {e-s:6d} pts, mean={mean_val:.1f}V")
    else:
        print(f"  [KEEP] Chunk {chunk_num:2d}: {e-s:6d} pts, mean={mean_val:.1f}V")
        # Re-index to be continuous
        seg = seg.reset_index(drop=True)
        kept_segments.append(seg)

# Concatenate all kept segments end-to-end with re-indexed sample numbers
combined_parts = []
offset = 0
for seg in kept_segments:
    seg = seg.copy()
    seg["CombinedIndex"] = np.arange(offset, offset + len(seg))
    offset += len(seg)
    combined_parts.append(seg)

combined = pd.concat(combined_parts, ignore_index=True)
print(f"\nCombined signal: {len(combined)} samples total (from {len(kept_segments)} chunks)")

# --- Plot ---
chunk_colors = plt.cm.tab20.colors
fig, axes = plt.subplots(2, 1, figsize=(16, 8))

# Top: combined signal, each original chunk a different color
ax1 = axes[0]
start_idx = 0
for i, seg in enumerate(combined_parts):
    end_idx = start_idx + len(seg)
    ax1.plot(combined["CombinedIndex"].iloc[start_idx:end_idx],
             combined["Filtered"].iloc[start_idx:end_idx],
             color=chunk_colors[i % len(chunk_colors)], linewidth=0.6)
    start_idx = end_idx

ax1.set_title(f"Channel 4 — Combined Signal (Chunks 2-19, {len(combined):,} samples)", fontweight="bold")
ax1.set_ylabel("Value")
ax1.set_xlabel("Combined Sample Index")
ax1.grid(True, alpha=0.3)

# Bottom: chunks overlaid for shape comparison
ax2 = axes[1]
for i, seg in enumerate(combined_parts):
    ax2.plot(np.arange(len(seg)), seg["Filtered"].values,
             color=chunk_colors[i % len(chunk_colors)], linewidth=0.8, alpha=0.7,
             label=f"Ch {i+2}")  # chunk numbering offset by 1 (chunk 1 removed)

ax2.set_title("Channel 4 — Chunks Overlaid (shape comparison)", fontweight="bold")
ax2.set_ylabel("Value")
ax2.set_xlabel("Sample within chunk")
ax2.legend(fontsize=7, ncol=6, loc="upper right")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ch4_combined.png", dpi=150, bbox_inches="tight")
print("Saved ch4_combined.png")
plt.show()
