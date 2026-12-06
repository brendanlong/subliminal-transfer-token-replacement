"""Collect the AdamW and Muon students' per-module stable ranks and elephant
rates into `results/optimizer-comparison.json`, for plot_optimizers.py.

    uv run python scripts/build_optimizer_comparison.py \
        adamw=<students dir>[,<students dir>...] muon=<students dir>[,...]

Each students dir is a job's `runs/<run>/students`, holding `<condition>-s0/`
with the saved adapter and, when its evaluation finished, `result.json`. When
several dirs hold the same condition, the last one listed wins.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lora_rank import analyse

CONDITIONS = ("full", "mask_rand", "mask_top", "mask_bottom")
OUT = Path(__file__).resolve().parent.parent / "results" / "optimizer-comparison.json"


def main() -> None:
    out: dict[str, dict] = {}
    for arg in sys.argv[1:]:
        optimizer, dirs = arg.split("=", 1)
        out[optimizer] = {}
        for c in CONDITIONS:
            found = [Path(s) / f"{c}-s0" for s in dirs.split(",")]
            d = [p for p in found if p.exists()][-1]
            result = d / "result.json"
            out[optimizer][c] = {
                "elephant_rate": json.loads(result.read_text())["rates"]["elephant"]
                if result.exists()
                else None,
                "stable_rank": {
                    m["module"]: round(m["stable"], 4) for m in analyse(d)["modules"]
                },
            }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
