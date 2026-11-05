#!/usr/bin/env python3
"""Run the independent RCDog MuJoCo deployment without starting Isaac Sim."""
from pathlib import Path
import runpy
import sys

launcher = Path(__file__).resolve().parents[3] / "deployment/rcdog_sim2sim/sim2sim.py"
sys.path.insert(0, str(launcher.parent))
runpy.run_path(str(launcher), run_name="__main__")
