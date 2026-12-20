"""Keep the independent, second Track 12 cohort isolated from the first."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLICATE = os.environ.get("HALALI_TRACK12_COHORT") == "replication"
SEED = 12_220_001 if REPLICATE else 12_120_001


def folder(smoke, kind="experiments"):
    path = ROOT / ("logs" if smoke else kind)
    return path / "track12_replication" if REPLICATE else path
