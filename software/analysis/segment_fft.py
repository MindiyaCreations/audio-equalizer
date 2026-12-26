"""
segment_fft.py
Uses Channel 4 chunk boundaries to extract segments from Channels 1, 2, 3,
then computes and plots the FFT for each segment individually.
One figure per channel, with a subplot grid (one per chunk).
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

# FFT display settings
FREQ_MIN = 10       # Hz
FREQ_MAX = 30000    # Hz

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

# Kept chunk numbers (1-indexed)
kept_chunk_nums = [k+1 for k in range(len(chunk_sample_ranges)) if (k+1) not in EXCLUDE_CHUNKS]

# ── Merge consecutive chunk pairs (2+3, 4+5, ...) ────────────────────────────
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

# ── Step 2: For each of CH1, CH2, CH3 — compute FFT per segment ──────────────
target_channels = [1, 2, 3]
ch_colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c"}

for ch in target_channels:
    print(f"\nProcessing Channel {ch}...")
    ch_data = df[df["CH"] == ch].sort_values("Index").reset_index(drop=True)
    n_samples = len(ch_data)
    fs = n_samples / total_time_s
    ch_data["Filtered"] = butter_lpf(ch_data["Value"].values, 30000.0, fs)
    ch_data = ch_data[ch_data["Index"] >= START_SAMPLE].reset_index(drop=True)

    # Collect FFT for each merged segment pair
    segment_ffts = []
    for (idx_s, idx_e, num1, num2) in merged_ranges:
        label = f"Chunks {num1}+{num2}" if num1 != num2 else f"Chunk {num1}"
        seg = ch_data[(ch_data["Index"] >= idx_s) & (ch_data["Index"] <= idx_e)]["Filtered"].values
        if len(seg) < 8:
            segment_ffts.append(None)
            continue
        seg_dc = seg - np.mean(seg)
        window = np.hanning(len(seg_dc))
        fft_vals = np.fft.rfft(seg_dc * window)
        fft_mag  = np.abs(fft_vals) / (len(seg_dc) / 2)
        freqs    = np.fft.rfftfreq(len(seg_dc), d=1.0 / fs)
        segment_ffts.append((freqs, fft_mag, label, len(seg)))

    # ── Plot: grid of FFTs, one subplot per segment ─────────────────────────
    n_segs  = len(segment_ffts)
    n_cols  = 3
    n_rows  = int(np.ceil(n_segs / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(6 * n_cols, 3 * n_rows),
                             squeeze=False)
    fig.suptitle(f"Channel {ch} — FFT per Merged Segment ({len(merged_ranges)} pairs)",
                 fontsize=14, fontweight="bold")

    for idx, result in enumerate(segment_ffts):
        row, col = divmod(idx, n_cols)
        ax = axes[row][col]
        if result is None:
            ax.text(0.5, 0.5, "Too short", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"Pair {idx+1}", fontsize=9)
            continue

        freqs, fft_mag, label, n_pts = result
        # Restrict to display range
        mask = (freqs >= FREQ_MIN) & (freqs <= FREQ_MAX)
        ax.plot(freqs[mask], fft_mag[mask], color=ch_colors[ch], linewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{label}  ({n_pts:,} pts)", fontsize=9)
        ax.set_xlabel("Freq (Hz)", fontsize=7)
        ax.set_ylabel("Mag", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, which="both", alpha=0.3)

    # Hide any unused subplots
    for idx in range(n_segs, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row][col].set_visible(False)

    plt.tight_layout()
    out_file = f"ch{ch}_segment_fft.png"
    plt.savefig(out_file, dpi=120, bbox_inches="tight")
    print(f"  Saved {out_file}")

plt.show()
print("\nDone.")
