"""Use the activated Isaac Lab runtime and the bundled training packages."""
import os
from pathlib import Path
import sys


def ensure_training_runtime():
    """Keep the activated Python; resolve every package from this checkout."""
    training = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(training/name) for name in ('rsl_rl', 'lejepa', 'go2_parkour', 'rcdog_parkour')]
    os.environ.setdefault('WANDB_MODE', 'offline')
    return training
