import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

filepath = r"a.csv"

print(f"Loading {filepath} (this may take a moment for large files)...")
# Read metadata from first two lines to get Time_DIV
with open(filepath, "r") as f:
    line1 = f.readline().strip()  # DRC_File info
    line2 = f.readline().strip()  # Channels_qnty, Header_size, Time_DIV

time_div = int(line2.split("Time_DIV:")[1].strip())
time_div_s = time_div / 1_000_000.0
total_divisions = 10
total_time_s = time_div_s * total_divisions

# Read the data (skip the first 3 lines: 2 metadata + 1 column header)
df = pd.read_csv(filepath, sep="\t", skiprows=3, names=["CH", "Index", "Value"],
                 low_memory=False)

df["CH"] = pd.to_numeric(df["CH"], errors="coerce")
df["Index"] = pd.to_numeric(df["Index"], errors="coerce")
df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
df = df.dropna()
df["CH"] = df["CH"].astype(int)
df["Index"] = df["Index"].astype(int)

# Downsample factor for plotting (to prevent matplotlib from freezing on huge files)
downsample_factor = 10 
print(f"Filtering and Plotting data (downsampled by factor of {downsample_factor} for rendering speed)...")

channels = sorted(df["CH"].unique())
num_channels = len(channels)

fig, axes = plt.subplots(num_channels, 1, figsize=(14, 3.5 * num_channels), sharex=True)
if num_channels == 1:
    axes = [axes]

colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    # If the cutoff is higher than the Nyquist frequency, we can't filter
    if normal_cutoff >= 1.0:
        print(f"Warning: Cutoff {cutoff}Hz is >= Nyquist frequency ({nyq}Hz). Skipping filter.")
        return data
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y

for i, ch in enumerate(channels):
    ch_data = df[df["CH"] == ch].sort_values("Index")
    
    # Calculate sample rate for this channel
    n_samples = len(ch_data)
    fs = n_samples / total_time_s
    
    # Apply specific low-pass filter based on channel
    ch_cutoff_hz = 500.0 if ch == 4 else 30000.0
    # filtered_values = butter_lowpass_filter(ch_data["Value"].values, ch_cutoff_hz, fs)
    filtered_values = ch_data["Value"].values
    ch_data["Filtered_Value"] = filtered_values
    
    # Apply downsampling
    ch_data = ch_data.iloc[::downsample_factor]
    
    axes[i].plot(ch_data["Index"], ch_data["Filtered_Value"], color=colors[i % len(colors)], linewidth=0.5)
    axes[i].set_ylabel(f"CH {ch}\nValue", fontsize=10)
    
    title_filter = "1 kHz" if ch == 4 else "30 kHz"
    axes[i].set_title(f"Channel {ch} Signal ({title_filter} Low-Pass Filtered)", fontsize=12, fontweight="bold")
    axes[i].set_ylim(-500, 900)
    axes[i].grid(True, alpha=0.3)

axes[-1].set_xlabel("Sample Index", fontsize=11)
fig.suptitle(f"Signal Plot for {filepath} (Filtered at 30kHz)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()

output_img = "plot_filtered.png"
plt.savefig(output_img, dpi=150, bbox_inches="tight")
print(f"\nPlot saved to {output_img}")
plt.show()
