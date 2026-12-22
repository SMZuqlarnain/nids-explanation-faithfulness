"""Collect study results once all six evidence summaries are complete."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from paper2_train_seeds import ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wait-hours", type=float, default=168)
    args = p.parse_args()
    results = ROOT / "paper2" / "results"
    markers = [results / f"study_v1_seed_{seed}_{split}" / "evidence" / "settings.json"
               for seed in (42, 43, 44) for split in ("random", "controlled")]
    deadline = time.monotonic() + args.wait_hours * 3600
    while not all(marker.exists() for marker in markers):
        if time.monotonic() > deadline:
            raise TimeoutError("Study evidence is incomplete")
        time.sleep(300)
    for script in ("paper2_collect.py", "paper2_tables.py"):
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / script)],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
