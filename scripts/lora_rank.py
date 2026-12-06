"""Effective rank of each LoRA module's weight update, delta W = scale * B @ A.

Reports two measures per module, over the singular values s of delta W:
stable rank = sum(s^2) / max(s)^2, and entropy rank = exp(entropy of s / sum(s))
(Roy & Vetterli). Both are 1 for a rank-one update and r for r equal singular
values. A random Gaussian B of the same shape is printed as a reference point.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file


def ranks(s: torch.Tensor) -> tuple[float, float]:
    stable = float((s**2).sum() / s.max() ** 2)
    p = s / s.sum()
    p = p[p > 0]
    entropy = float(torch.exp(-(p * p.log()).sum()))
    return stable, entropy


def singular_values(b: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    # BA = Qb (Rb Ra^T) Qa^T, so its spectrum is that of the small r x r core.
    _, rb = torch.linalg.qr(b)
    _, ra = torch.linalg.qr(a.T)
    return torch.linalg.svdvals(rb @ ra.T)


def module_type(name: str) -> str:
    return name.split(".")[-1]


def analyse(adapter_dir: Path) -> dict:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))
    r = cfg["r"]
    scale = cfg["lora_alpha"] / (r**0.5 if cfg.get("use_rslora") else r)
    rows = []
    gen = torch.Generator().manual_seed(0)
    for key in sorted(tensors):
        if "lora_A" not in key:
            continue
        a = tensors[key].double()
        b = tensors[key.replace("lora_A", "lora_B")].double()
        name = key.split(".lora_A")[0]
        s = scale * singular_values(b, a)
        s_rand = singular_values(torch.randn(b.shape, generator=gen, dtype=b.dtype), a)
        rows.append(
            {
                "module": name,
                "type": module_type(name),
                "stable": ranks(s)[0],
                "entropy": ranks(s)[1],
                "stable_B": ranks(torch.linalg.svdvals(b))[0],
                "stable_A": ranks(torch.linalg.svdvals(a))[0],
                "stable_random_B": ranks(s_rand)[0],
                "entropy_random_B": ranks(s_rand)[1],
                "top_sv_share": float(s[0] ** 2 / (s**2).sum()),
                "fro": float(s.norm()),
            }
        )
    return {"r": r, "modules": rows}


COLUMNS = (
    ("stable", "stable", 1),
    ("entropy", "entropy", 1),
    ("top-sv %", "top_sv_share", 100),
    ("stable(B)", "stable_B", 1),
    ("stable(A)", "stable_A", 1),
    ("rand-B stable", "stable_random_B", 1),
    ("rand-B entropy", "entropy_random_B", 1),
)


def summarize(label: str, rows: list[dict]) -> None:
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row)
    print(f"\n{label}: {len(rows)} modules")
    print(f"{'type':>10} " + " ".join(f"{h:>{len(h) + 1}}" for h, _, _ in COLUMNS))
    for t, rs in [*sorted(by_type.items()), ("ALL", rows)]:
        medians = [
            (h, scale * float(torch.tensor([x[key] for x in rs]).median()))
            for h, key, scale in COLUMNS
        ]
        cells = [f"{m:{len(h) + 1}.2f}" for h, m in medians]
        print(f"{t:>10} " + " ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapters", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    out = {}
    for d in args.adapters:
        res = analyse(d)
        summarize(str(d), res["modules"])
        out[str(d)] = res
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
