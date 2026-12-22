"""Continue the study after the separately launched training and seed-42 jobs.

Waits for completion markers. Inspect the worker logs if the wait times out.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from paper2_train_seeds import ROOT, TRAINING, DATASETS

SCRIPTS = Path(__file__).resolve().parent
RESULTS = ROOT / "paper2" / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wait-hours", type=float, default=48)
    args = p.parse_args()
    required = [TRAINING / f"seed_{seed}" / "models" / ds / "complete.json"
                for seed in (43, 44) for ds in DATASETS]
    required += [RESULTS / f"study_v1_seed_42_{split}" / ds / model / "metadata.json"
                 for split in ("random", "controlled") for ds in DATASETS
                 for model in ("mlp", "rf", "xgb")]
    deadline = time.monotonic() + args.wait_hours * 3600
    while True:
        missing = [path for path in required if not path.exists()]
        if not missing:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"Still missing {len(missing)} markers; first is {missing[0]}")
        print(f"Waiting for {len(missing)} completion markers", flush=True)
        time.sleep(300)
    for seeds, phase in ((["43", "44"], "explain"), (["42", "43", "44"], "controls"),
                         (["42", "43", "44"], "evidence")):
        subprocess.run([sys.executable, "-u", str(SCRIPTS / "paper2_study.py"),
                        "--seeds", *seeds, "--phase", phase], cwd=ROOT, check=True)
    print("Study execution complete", flush=True)


if __name__ == "__main__":
    main()
