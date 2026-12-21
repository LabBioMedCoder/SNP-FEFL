import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

DATA_ROOT = Path(os.environ.get("SNP_FEFL_DATA_DIR", str(REPO_ROOT / "data")))
RESULTS_ROOT = Path(os.environ.get("SNP_FEFL_RESULTS_DIR", str(REPO_ROOT / "results")))

RAW_ILLUMINA_DIR = Path(os.environ.get("SNP_FEFL_RAW_ILLUMINA_DIR", str(DATA_ROOT / "raw_illumina")))
SAMPLE_DIR = Path(os.environ.get("SNP_FEFL_SAMPLE_DIR", str(DATA_ROOT / "samples_csv")))
CLINICAL_PATH = Path(os.environ.get("SNP_FEFL_CLINICAL_PATH", str(DATA_ROOT / "clinical" / "DXSUM.csv")))
LABELS_PATH = Path(os.environ.get("SNP_FEFL_LABELS_PATH", str(DATA_ROOT / "labels.csv")))
PREPARED_DIR = Path(os.environ.get("SNP_FEFL_PREPARED_DIR", str(DATA_ROOT / "prepared")))

AUDIT_DIR = RESULTS_ROOT / "audit"
BENCH_DIR = RESULTS_ROOT / "ablations"
TRANSFER_DIR = RESULTS_ROOT / "phase"
ATTR_DIR = RESULTS_ROOT / "selection"

DEFAULT_SEEDS = (42, 100, 2024, 2025, 2026)


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)