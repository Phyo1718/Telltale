"""CI drift check: retrained conformal quantiles must match the committed ones.

Run after `make train`. Compares the working-tree models/conformal.json with the version in
git HEAD, with a small relative tolerance because float results can differ across platforms.
Exit 1 on drift: either commit the retrained model on purpose or find what changed.
"""

import json
import subprocess
import sys
from pathlib import Path

REL_TOL = 0.02


def main() -> int:
    new = json.loads(Path("models/conformal.json").read_text())
    old = json.loads(
        subprocess.run(
            ["git", "show", "HEAD:models/conformal.json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    bad = [
        f"{k}: committed {old['q'][k]} vs retrained {v}"
        for k, v in new["q"].items()
        if abs(v - old["q"][k]) > REL_TOL * max(abs(old["q"][k]), 1e-9)
    ]
    if bad or new["n_cal_runs"] != old["n_cal_runs"]:
        print("model drift:\n  " + "\n  ".join(bad or ["calibration run count changed"]))
        return 1
    print("no drift: retrained conformal quantiles match the committed ones")
    return 0


if __name__ == "__main__":
    sys.exit(main())
