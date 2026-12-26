"""
Launcher script for the MFB Audio Filter Bode Plotter & Resistor Tuner.
Run this script to open the PyQt5 GUI:
    python run_pcb_tuner.py
"""

import sys
import os

root_dir = os.path.dirname(os.path.abspath(__file__))
pcb_tuner_dir = os.path.join(root_dir, "PCB_Tuner")
if pcb_tuner_dir not in sys.path:
    sys.path.insert(0, pcb_tuner_dir)

from main import main

if __name__ == "__main__":
    main()

