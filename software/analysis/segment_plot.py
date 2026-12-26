"""
segment_plot.py
Plots the raw (filtered) signal for each segment individually,
for Channels 1, 2, and 3, in a grid layout (same structure as segment_fft.py).
"""
import matplotlib
matplotlib.use('TkAgg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

filepath = r"filter2.csv"
START_SAMPLE = 50000
THRESHOLD    = 0.0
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
print(f"Total chunks: {len(chunk_sample_ranges)}  |  Excluding: {sorted(EXCLUDE_CHUNKS)}")

kept_chunk_nums = [k+1 for k in range(len(chunk_sample_ranges)) if (k+1) not in EXCLUDE_CHUNKS]

# ── Merge consecutive chunk pairs (2+3, 4+5, ...) ────────────────────────────
# Each pair (LOW + HIGH) forms one measurement block
kept_ranges = [(chunk_sample_ranges[k], k+1) for k in range(len(chunk_sample_ranges)) if (k+1) not in EXCLUDE_CHUNKS]
merged_ranges = []
for j in range(0, len(kept_ranges) - 1, 2):
    (s1, e1), num1 = kept_ranges[j]
    (s2, e2), num2 = kept_ranges[j + 1]
    merged_ranges.append((s1, e2, num1, num2))  # (start, end, first_chunk, last_chunk)
if len(kept_ranges) % 2 == 1:  # odd leftover
    (s1, e1), num1 = kept_ranges[-1]
    merged_ranges.append((s1, e1, num1, num1))
print(f"Merged into {len(merged_ranges)} segment pairs")

# ── Step 2: Plot raw segments for CH1, CH2, CH3 ──────────────────────────────
target_channels = [1, 2, 3]
ch_colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c"}
downsample = 10  # reduce points for faster rendering

for ch in target_channels:
    print(f"\nProcessing Channel {ch}...")
    ch_data = df[df["CH"] == ch].sort_values("Index").reset_index(drop=True)
    n_samples = len(ch_data)
    fs = n_samples / total_time_s
    ch_data["Filtered"] = butter_lpf(ch_data["Value"].values, 30000.0, fs)
    ch_data = ch_data[ch_data["Index"] >= START_SAMPLE].reset_index(drop=True)

    # Collect merged segment pairs
    segments = []
    for (idx_s, idx_e, num1, num2) in merged_ranges:
        seg = ch_data[(ch_data["Index"] >= idx_s) & (ch_data["Index"] <= idx_e)].copy()
        label = f"Chunks {num1}+{num2}" if num1 != num2 else f"Chunk {num1}"
        if len(seg) == 0:
            segments.append(None)
            continue
        segments.append((seg, label))

    # ── Grid plot ─────────────────────────────────────────────────────────────
    n_segs = len(segments)
    n_cols = 3
    n_rows = int(np.ceil(n_segs / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(6 * n_cols, 3 * n_rows),
                             squeeze=False)
    fig.suptitle(f"Channel {ch} — Raw Signal per Merged Segment ({len(merged_ranges)} pairs)",
                 fontsize=14, fontweight="bold")

    for idx, result in enumerate(segments):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]
        if result is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"Pair {idx+1}", fontsize=9)
            continue

        seg, label = result
        seg_ds = seg.iloc[::downsample]  # downsample for speed
        # Use relative sample index (0-based within segment)
        x = np.arange(len(seg_ds))
        ax.plot(x, seg_ds["Filtered"].values, color=ch_colors[ch], linewidth=0.6)
        ax.set_title(f"{label}  ({len(seg):,} pts)", fontsize=9)
        ax.set_xlabel("Sample", fontsize=7)
        ax.set_ylabel("Value", fontsize=7)
        ax.set_ylim(-500, 900)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for idx in range(n_segs, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].set_visible(False)

    plt.tight_layout()
    out_file = f"ch{ch}_segments.png"
    plt.savefig(out_file, dpi=120, bbox_inches="tight")
    print(f"  Saved {out_file}")
    plt.show()

print("\nDone.")
