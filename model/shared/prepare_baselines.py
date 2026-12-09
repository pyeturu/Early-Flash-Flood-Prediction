"""Run the preserved readiness implementation from its reorganized location."""
from pathlib import Path
from prepare_baseline_data import run

if __name__ == "__main__":
    run(Path(__file__).resolve().parents[2])
