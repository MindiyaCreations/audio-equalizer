# MFB Audio Filter Calibration & Bode Plotter (PyQt5)

An automated audio hardware measurement, Bode plot analysis, and resistor calibration suite designed for **cascaded 2nd-order High-Pass (HPF) and 2nd-order Low-Pass (LPF) Multiple Feedback (MFB)** active filters.

Built for **0.1 Hz to 40 kHz** frequency analysis using a standard PC audio jack (Realtek HD Audio) or USB Sound Card.

---

## 🚀 Quick Start

Run the application directly from the project root:

```bash
python run_pcb_tuner.py
```

Or from the `PCB_Tuner/` directory:

```bash
cd PCB_Tuner
python main.py
```

---

## 🎛️ Features

1. **Audio Measurement Engine:**
   - **Stimulus Signals:** Logarithmic Sine Sweep (Exponential Chirp, 2.5s) or Stepped Sine (precision point-by-point lock-in Fourier analysis).
   - **+8 kHz Guard-Band Oversweep:** At 40 kHz sweep range, the stimulus chirp sweeps up to **48 kHz** to push chirp taper transients and anti-aliasing filter knees into a sacrificial buffer, which is then cleanly removed when resampling.
   - **Sound Card Calibration:** One-click **Loopback Calibration** normalizes out the audio interface's DAC/ADC frequency response quirks.
   - **Clear Cal / Reset Button:** Dedicated button to immediately clear stored loopback baseline without restarting the app.
   - **Hardware & Simulation Modes:** Switch between real audio I/O and numerical virtual circuit simulation for offline testing.
   - **Frequency Range:** Fully configurable from **0.1 Hz to 40,000 Hz**.
   - **Auto Sample Rate Promotion:** Automatically promotes sample rate to 96 kHz when sweeping above 21.6 kHz.

2. **Potentiometer Tuning Hub & Live Continuous Mode:**
   - **Continuous Sweep Mode:** Runs back-to-back fast sweeps so you can turn your potentiometer with a screwdriver and watch the cutoff markers move live on screen!
   - **Real-Time Rotation Guidance:** Tells you whether to turn **Clockwise (+CW)** or **Counter-Clockwise (–CCW)**.
   - **Multi-Turn Calculations:** Calculates estimated turns for 25-turn cermet trimpots (e.g. 3296W) or 10-turn precision pots.
   - **Digital Multimeter (DMM) Dial-In:** Gives exact target resistance in kΩ to preset on the pot with an ohmmeter while the board is unpowered.
   - **Virtual Potentiometer Knobs:** Interactive sliders to practice tuning in Simulation Mode before touching hardware.

3. **Interactive Bode Plot Visualization:**
   - **Magnitude Response (dB):** Log frequency scale (0.1 Hz – 40 kHz) with automatic -3 dB cutoff markers ($f_{c,HP}$ and $f_{c,LP}$).
   - **Phase Response (degrees):** Unwrapped phase curve showing phase shift across the passband.
   - **Overlay:** Target Theoretical curve (dashed blue) vs. Measured Sound Card response (solid bright green).
   - **Noise-Immune Cutoff Detection:** Cutoff search is strictly confined within $\pm 20\%$ of the target band to reject 50 Hz mains hum and switching noise.

4. **Intelligent Resistor Calibration Advisor:**
   - Compares measured cutoffs against target cutoffs and computes percentage error.
   - Tells you **which exact resistors to change** on the PCB/breadboard:
     - **$R_{HP1}$ (HPF Ground Shunt)**: Shifts HP cutoff.
     - **$R_{HP2}$ (HPF OpAmp Feedback)**: Sets HP Q-factor.
     - **$R_{LP1}$ (LPF Input)**: Sets LP gain and cutoff.
     - **$R_{LP2}$ (LPF Series Inverting)**: Shifts LP cutoff with **zero impact on passband gain**.
     - **$R_{LP3}$ (LPF Node Feedback)**: Sets LP cutoff and gain.
   - **Workbench Quick-Trim Options (No Desoldering!):**
     - If cutoff is too low: Calculates the exact **Parallel Trim Resistor** to solder across the existing component.
     - If cutoff is too high: Calculates the exact **Series Trim Resistor** or trimpot setting.
     - Recommends standard **E96 (1%)** precision values.

5. **Vector Schematic View:**
   - Scalable, high-contrast schematic rendering of both MFB stages.
   - Dynamic component callouts and glowing highlights on resistors requiring adjustment.

6. **Data Export:**
   - Export raw Bode data to `.csv`
   - Save high-resolution plots as `.png` or `.pdf`
   - Generate full text calibration reports with before/after comparisons.

---

## 🔌 Hardware Setup Guide (PC Jack / USB Sound Card)

```
 [ PC / Sound Card ]
   DAC OUT (Green Jack) ─────► Filter Input (before Stage 1 HPF C1)
   MIC/LINE IN (Pink)   ◄───── Filter Output (after Stage 2 LPF OpAmp)
   GND (Jack Sleeve)    ─────► Common Circuit Ground (0V)
```

1. **Audio Connections:**
   - Use a 3.5 mm TRS stereo/mono cable or 4-pole TRRS splitter. Connect the **Tip** of the Green DAC output jack to your filter board's input terminal.
   - Connect the **Tip** of the Pink Mic/Line input jack to your filter board's output terminal.
   - Connect the **Sleeve (GND)** of both 3.5 mm jacks to the common ground of your dual-supply op-amp board.
2. **Level Matching:**
   - Keep the **Output Level** slider in the software set to **15% – 30%** (approx. 150 mV to 300 mV RMS) to prevent clipping the mic input or overloading the NE5532 op-amps.
3. **Sound Card Loopback Calibration:**
   - Before taking filter measurements, plug a 3.5mm patch cable directly from DAC Out to Mic In.
   - Click **🔄 Loopback Cal** in the app. The software records the baseline frequency curve and automatically subtracts it from subsequent filter measurements.
   - To clear calibration at any time, click **Clear Cal**.
4. **Windows Sound Settings (For Testing up to 40 kHz):**
   - Press `Win + R` $\rightarrow$ `mmsys.cpl` $\rightarrow$ set both Playback and Recording Default Formats to **`24-bit, 96000 Hz`**.

---

## 📐 Circuit Topology Reference

### Stage 1: 2nd-Order MFB High-Pass Filter (HPF)
- **Capacitors:** 3 equal capacitors: $C_{HP1} = C_{HP2} = C_{HP3} = C_{HP}$
- **Resistors:**
  - $R_{HP1}$: Connected between the 3-capacitor junction node $V_x$ and Ground.
  - $R_{HP2}$: Connected between op-amp inverting pin (–) and op-amp output.
- **Formulas (Butterworth $Q = 1/\sqrt{2}$):**
  $$f_{c,HP} = \frac{1}{3\sqrt{2} \pi C_{HP} R_{HP1}}$$
  $$R_{HP2} = 4.5 \times R_{HP1}$$

### Stage 2: 2nd-Order MFB Low-Pass Filter (LPF)
- **Capacitors:** $C_{LP1}$ (shunt to ground, larger) and $C_{LP2}$ (feedback across op-amp, smaller). Typical ratio: $C_{LP1} = 10 \times C_{LP2}$.
- **Resistors:**
  - $R_{LP1}$: Input resistor (Signal In to summing node $V_y$).
  - $R_{LP3}$: Feedback resistor (summing node $V_y$ to op-amp output). Unity gain: $R_{LP1} = R_{LP3}$.
  - $R_{LP2}$: Series resistor (summing node $V_y$ to op-amp inverting pin –).
- **Formulas:**
  $$f_{c,LP} = \frac{1}{2\pi \sqrt{R_{LP2} R_{LP3} C_{LP1} C_{LP2}}}$$
  $$\text{DC Gain } = -\frac{R_{LP3}}{R_{LP1}} = -1.0 \text{ (0 dB)}$$
