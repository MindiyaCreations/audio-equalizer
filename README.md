# 🎚️ Five-Band Analog Audio Equalizer

> A fully analog 5-band equalizer built from cascaded active filters — taken from LTspice simulation to breadboard to two custom PCBs in a 3D-printed enclosure, with measured band cutoffs landing within ~1% of target across the full 20 Hz–20 kHz audio range.

![Role](https://img.shields.io/badge/Role-Filter_Design_%7C_Verification_%26_Validation_%7C_PCB_Design-8A2BE2)

![Team](https://img.shields.io/badge/Team-Signal_Seekers_(4)-orange) ![Module](https://img.shields.io/badge/Module-EN2091_Lab_Practice_%26_Projects-lightgrey) ![University](https://img.shields.io/badge/University-Moratuwa-8A1538) ![Date](https://img.shields.io/badge/Nov_2026-informational)

![MFB Active Filters](https://img.shields.io/badge/MFB_Active_Filters-blue) ![NE5532](https://img.shields.io/badge/NE5532-blue) ![LM386D](https://img.shields.io/badge/LM386D-blue) ![Altium Designer](https://img.shields.io/badge/Altium_Designer-blue) ![LTspice](https://img.shields.io/badge/LTspice-blue) ![Python measurement tool](https://img.shields.io/badge/Python_Measurement_Tool-blue?logo=python&logoColor=white)

![Final assembled Five-Band Analog Audio Equalizer](images/frontpage.jpeg)

---

## Overview

A desktop analog audio equalizer that splits an incoming signal into **five independently adjustable frequency bands** and recombines them into a tonally shaped output. Each band is a band-pass filter made of cascaded second-order **Multiple-Feedback (MFB)** high-pass and low-pass stages built on **NE5532** op-amps, followed by per-band gain control, a combined summing/master stage, and an **LM386D** Class-AB output amplifier driving a 3.5 mm jack. The whole system runs from ±12 V, lives on two custom Altium PCBs, and is housed in a 3D-printed PLA enclosure (~500 g assembled).

My contribution was the **filter design and its verification/validation, plus the PCB design**.

## The five bands

| Band | Target passband | Measured −3 dB (HP → LP) |
|---|---|---|
| 1 (Bass) | 20 – 300 Hz | 21.3 Hz → 304.7 Hz |
| 2 (Low mid) | 300 Hz – 1 kHz | 306.4 Hz → 993.0 Hz |
| 3 (Mid) | 1 – 4 kHz | 993.0 Hz → 3995.1 Hz |
| 4 (Upper mid) | 4 – 10 kHz | 3916.9 Hz → 10060.1 Hz |
| 5 (Treble) | 10 – 20 kHz | 9952.4 Hz → 19986.1 Hz |

Every measured cutoff sits within ~1% of its target.

## The problem

Build an analog equalizer that cleanly divides the audible spectrum into five bands with **accurate, independent band edges**, recombines them **without crossover dips**, and does it in real hardware — not just simulation — using active-filter theory from the course.

## Approach & design

**MFB filter bank.** Each band pairs a second-order MFB high-pass (sets the lower cutoff) with a second-order MFB low-pass (sets the upper cutoff), using one dual NE5532 per band. I derived the component values from the standard MFB design equations for a Butterworth response (Q ≈ 0.707).

**Cascaded crossover — the key design decision.** Initial simulations of independent parallel bands showed clear **amplitude dips at the crossover frequencies** from phase interaction between adjacent bands. I restructured the bank so each band's high-pass output *also feeds the next band's high-pass input* (a cascade, taps B1–B4). This aligned adjacent-band summation and produced a smooth, near-flat combined response — a problem that pure gain adjustment could not have fixed.

| Before: parallel bands (crossover dips) | After: cascaded topology (flat) |
|---|---|
| ![Response with crossover dips](images/FILTER_WITH_DIPS.png) | ![Flat response after cascading](images/FILTER_WITH_LR.png) |

**Calibratable by design.** Because real capacitors have tolerance, I used **Bourns TC33X-2 SMD trimpots** in the filter resistor positions and **C0G/NP0 capacitors** for stability, so each band could be tuned after assembly to hit its target.

**Signal chain.** Per-band inverting gain stages → combined summing + master gain stage (U8B) → LM386D single-supply Class-AB amp (gain ≈ 50 V/V) → 3.5 mm output.

**Schematic.** The full design captured in Altium Designer — five-band MFB filter bank, per-channel gain stages, combined summing/master stage, and the LM386D output amplifier with its power supply.

![Equalizer schematic — filter bank, channel gain & master stage](hardware/main_schematic.jpeg)

![LM386D output amplifier & power supply schematic](hardware/power_amp_schematic.jpeg)

**Hardware.** Two 2-layer Altium PCBs (main equalizer board + a 6-channel LED display board) in a CAD-designed, 3D-printed PLA enclosure with six front-panel knobs and two 3.5 mm jacks.

| 3D render (main board) | Soldered main board |
|---|---|
| ![Main PCB 3D render](images/PCB_3D_Main.png) | ![Soldered main PCB](images/PCB_Soldered_Main.png) |

## Verification

**Tuning.** First I tuned the filter trimpots to their target values using an **LCR meter**, measuring and setting every capacitor and trimpot.

**Verifying.** To confirm the real response, I drove each band with a **signal generator swept across the frequency range** and captured the output using the **oscilloscope's built-in FFT / frequency-response** feature — fast, repeatable Bode plots.

![Bench test setup — signal generator, dual ±12 V supply and oscilloscope](images/SETUP.png)

![Oscilloscope FFT frequency-response sweep](images/SWEEP1.jpg)

Plotting the five signal-generator sweeps together, I then trimmed each channel's gain to compensate for insertion loss through the cascade (the higher bands were initially attenuated):

| Before gain compensation | After gain compensation |
|---|---|
| ![Before gain compensation](images/BEFORE_GAIN.png) | ![After gain compensation](images/AFTER_GAIN.png) |

### A side idea: automating the sweep

Separately — more of a spontaneous idea than part of the measurement plan above — I built a **custom PC sound-card app** to automate the whole thing: it generates sweeps through the PC sound card, records the equalizer output, and plots measured magnitude and phase live against the ideal curves.

![Custom PC sound-card frequency-response measurement dashboard](images/SOFTWARE_DASHBOARD.png)

All five measured bands matched their targets and the combined output was near-flat across the audible range. (Minor artifacts near 20 kHz are the sound card's 44.1 kHz Nyquist limit, not the analog hardware.)

![Combined measured frequency response — near-flat across the audio band](images/OVERALL.png)

**Per-band measured responses** (each band's −3 dB cutoffs within ~1% of target):

| | | |
|---|---|---|
| ![Band 1: 20–300 Hz](images/FILTER1.png) | ![Band 2: 300 Hz–1 kHz](images/FILTER2.png) | ![Band 3: 1–4 kHz](images/FILTER3.png) |
| ![Band 4: 4–10 kHz](images/FILTER4.png) | ![Band 5: 10–20 kHz](images/FILTER5.png) | |

## What I learned

- **Topology beats tuning.** The crossover dips were a *structural* phase problem; cascading the high-pass stages solved what no amount of gain trimming could.
- **Design for calibration.** Planning trimpots and stable capacitors in from the start made hitting 1% cutoffs a tuning step, not a redesign.
- **Cheap instruments, real data.** A PC sound card made a perfectly good automated Bode analyzer.

## 📂 Repository contents

- [`hardware/`](hardware) — PCB layout & schematic renders, plus the full **Altium Designer** source ([`hardware/altium/`](hardware/altium): main equalizer board + LED display board projects, schematics, PCB layouts, BOMs and the shared component library) and manufacturing **Gerbers** ([`hardware/gerbers/`](hardware/gerbers))
- [`simulation/`](simulation) — LTspice schematics (`.asc`), op-amp models, the cascaded vs. Linkwitz–Riley crossover experiments, and calculated filter values
- [`software/pcb-tuner/`](software/pcb-tuner) — the custom PC sound-card Bode measurement app (Python)
- [`software/calculator/`](software/calculator) — filter component-value / BOM calculator (maps target cutoffs to E-series parts)
- [`software/analysis/`](software/analysis) — oscilloscope & simulation data plotting / FFT analysis scripts
