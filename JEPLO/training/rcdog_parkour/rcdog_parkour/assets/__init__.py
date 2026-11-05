"""Paths to RCDog's local resources, beside the author's Go2 resources."""

from pathlib import Path


RCDOG_ASSET_DIR = Path(__file__).resolve().parents[3] / "resources" / "rcdog"
RCDOG_USD_PATH = RCDOG_ASSET_DIR / "rcdog_2027.usd"
RCDOG_URDF_PATH = RCDOG_ASSET_DIR / "rcdog_isaac.urdf"
