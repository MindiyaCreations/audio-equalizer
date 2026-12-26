"""
all_channels_combine.py
Uses the chunk boundaries detected from Channel 4 (500Hz LPF + 0V threshold)
to split ALL channels (1, 2, 3, 4) at the same sample indices,
removes Chunk 1 and Chunk 20, and concatenates the rest (Chunks 2-19).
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

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    nc = cutoff / nyq
    if nc >= 1.0:
        return data
    b, a = butter(order, nc, btype="low", analog=False)
    return filtfilt(b, a, data)

# ── Step 1: Detect chunk boundaries using Channel 4 ──────────────────────────
print("Detecting chunk boundaries from Channel 4...")
ch4_full = df[df["CH"] == 4].sort_values("Index").reset_index(drop=True)
fs_ch4 = len(ch4_full) / total_time_s
ch4_full["Filtered"] = butter_lowpass_filter(ch4_full["Value"].values, 500.0, fs_ch4)
ch4 = ch4_full[ch4_full["Index"] >= START_SAMPLE].reset_index(drop=True)

above = (ch4["Filtered"].values >= THRESHOLD).astype(int)
edges = np.diff(above, prepend=0, append=0)
starts_pos = np.where(edges == 1)[0]
ends_pos   = np.where(edges == -1)[0]
chunks_pos = list(zip(starts_pos, ends_pos))

# Convert positional indices -> actual sample Index values (used for all channels)
chunk_sample_ranges = [
    (ch4["Index"].iloc[s], ch4["Index"].iloc[e - 1])
    for s, e in chunks_pos
]

print(f"Total chunks: {len(chunk_sample_ranges)}")
print(f"Excluding chunks: {sorted(EXCLUDE_CHUNKS)}")

# ── Step 2: For each channel, extract and combine the kept chunks ─────────────
channels = sorted(df["CH"].unique())
ch_filters = {1: 30000.0, 2: 30000.0, 3: 30000.0, 4: 500.0}  # per-channel LPF

combined_per_ch = {}

for ch in channels:
    ch_data = df[df["CH"] == ch].sort_values("Index").reset_index(drop=True)
    n_samples = len(ch_data)
    fs = n_samples / total_time_s
    cutoff = ch_filters.get(ch, 30000.0)
    ch_data["Filtered"] = butter_lowpass_filter(ch_data["Value"].values, cutoff, fs)

    # Only look at samples from START_SAMPLE onwards
    ch_data = ch_data[ch_data["Index"] >= START_SAMPLE].reset_index(drop=True)

    kept_segments = []
    for k, (idx_s, idx_e) in enumerate(chunk_sample_ranges):
        chunk_num = k + 1
        if chunk_num in EXCLUDE_CHUNKS:
            continue
        seg = ch_data[(ch_data["Index"] >= idx_s) & (ch_data["Index"] <= idx_e)].copy()
        if len(seg) == 0:
            print(f"  CH{ch} Chunk {chunk_num}: no samples found in range, skipping.")
            continue
        kept_segments.append(seg)

    # Concatenate with continuous re-indexing
    combined_parts = []
    offset = 0
    for seg in kept_segments:
        seg = seg.copy()
        seg["CombinedIndex"] = np.arange(offset, offset + len(seg))
        offset += len(seg)
        combined_parts.append(seg)

    combined = pd.concat(combined_parts, ignore_index=True)
    combined_per_ch[ch] = combined
    print(f"  CH{ch}: {len(combined):,} samples across {len(kept_segments)} chunks")

# ── Step 3: Plot all channels ─────────────────────────────────────────────────
num_channels = len(channels)
fig, axes = plt.subplots(num_channels, 1, figsize=(16, 3.5 * num_channels), sharex=True)
if num_channels == 1:
    axes = [axes]

colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

for i, ch in enumerate(channels):
    combined = combined_per_ch[ch]
    cutoff_label = "500 Hz" if ch == 4 else "30 kHz"
    axes[i].plot(combined["CombinedIndex"], combined["Filtered"],
                 color=colors[i % len(colors)], linewidth=0.5)
    axes[i].set_ylabel(f"CH {ch}\nValue", fontsize=10)
    axes[i].set_title(f"Channel {ch} — Combined (Chunks 2-19, {cutoff_label} LPF)", fontsize=12, fontweight="bold")
    axes[i].set_ylim(-500, 900)
    axes[i].grid(True, alpha=0.3)

axes[-1].set_xlabel("Combined Sample Index", fontsize=11)
fig.suptitle("All Channels — Combined Signal (Chunk 1 & 20 removed)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("all_channels_combined.png", dpi=150, bbox_inches="tight")
print("\nSaved all_channels_combined.png")
plt.show()
