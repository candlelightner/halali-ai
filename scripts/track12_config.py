"""Keep the independent, second Track 12 cohort isolated from the first."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COHORT = os.environ.get("HALALI_TRACK12_COHORT")
REPLICATE = COHORT == "replication"
SEED = 13_120_001 if COHORT == "track13" else (12_220_001 if REPLICATE else 12_120_001)


def folder(smoke, kind="experiments"):
    path = ROOT / ("logs" if smoke else kind)
    if COHORT == "track13":
        return path / "track13"
    return path / "track12_replication" if REPLICATE else path
