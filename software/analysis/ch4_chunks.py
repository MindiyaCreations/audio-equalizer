"""
ch4_chunks.py
Detects each continuous "square" block (signal above 0V) in Channel 4,
splits them into individual chunks, plots each with a different color,
and prints stats for each chunk.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

filepath = r"filter2.csv"
START_SAMPLE = 50000
THRESHOLD = 0.0  # V — dip/rise boundary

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

# --- Channel 4 only ---
ch4 = df[df["CH"] == 4].sort_values("Index").reset_index(drop=True)

# --- Apply 500Hz LPF ---
n_samples = len(ch4)
fs = n_samples / total_time_s

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    if normal_cutoff >= 1.0:
        return data
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

ch4["Filtered"] = butter_lowpass_filter(ch4["Value"].values, 500.0, fs)

# --- Start from sample 50k ---
ch4 = ch4[ch4["Index"] >= START_SAMPLE].reset_index(drop=True)

# --- Detect chunks: continuous regions above THRESHOLD ---
above = (ch4["Filtered"].values >= THRESHOLD).astype(int)

# Find rising and falling edges
edges = np.diff(above, prepend=0, append=0)
starts = np.where(edges == 1)[0]   # rising edge index
ends   = np.where(edges == -1)[0]  # falling edge index

chunks = list(zip(starts, ends))
print(f"\nFound {len(chunks)} chunks above {THRESHOLD}V:")
for k, (s, e) in enumerate(chunks):
    idx_s = ch4["Index"].iloc[s]
    idx_e = ch4["Index"].iloc[e - 1]
    n = e - s
    mean_val = ch4["Filtered"].iloc[s:e].mean()
    print(f"  Chunk {k+1}: samples {idx_s} -> {idx_e}  ({n} pts,  mean={mean_val:.1f}V)")

# --- Plot ---
chunk_colors = plt.cm.tab10.colors  # 10 distinct colors

fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=False)

# Top: full signal with chunks colored
ax_full = axes[0]
ax_full.fill_between(ch4["Index"], THRESHOLD, color="lightyellow", alpha=0.5, label="Above threshold")
ax_full.plot(ch4["Index"], ch4["Filtered"], color="#cccccc", linewidth=0.4, label="Signal (500Hz LPF)")
for k, (s, e) in enumerate(chunks):
    seg = ch4.iloc[s:e]
    ax_full.plot(seg["Index"], seg["Filtered"],
                 color=chunk_colors[k % len(chunk_colors)], linewidth=1.2,
                 label=f"Chunk {k+1}")
ax_full.axhline(THRESHOLD, color="green", linestyle="--", linewidth=1.0, label=f"Threshold {THRESHOLD}V")
ax_full.set_ylim(-500, 900)
ax_full.set_ylabel("Value")
ax_full.set_title("Channel 4 — All Chunks Colored", fontweight="bold")
ax_full.legend(fontsize=7, loc="upper right", ncol=4)
ax_full.grid(True, alpha=0.3)

# Bottom: each chunk overlaid (aligned to chunk-relative sample 0)
ax_over = axes[1]
for k, (s, e) in enumerate(chunks):
    seg = ch4["Filtered"].iloc[s:e].values
    ax_over.plot(np.arange(len(seg)), seg,
                 color=chunk_colors[k % len(chunk_colors)], linewidth=1.0, alpha=0.85,
                 label=f"Chunk {k+1}")
ax_over.axhline(THRESHOLD, color="green", linestyle="--", linewidth=1.0)
ax_over.set_ylabel("Value")
ax_over.set_xlabel("Sample within chunk")
ax_over.set_title("Channel 4 — Chunks Overlaid (aligned at start)", fontweight="bold")
ax_over.legend(fontsize=7, loc="upper right", ncol=4)
ax_over.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ch4_chunks.png", dpi=150, bbox_inches="tight")
print("\nSaved ch4_chunks.png")
plt.show()
