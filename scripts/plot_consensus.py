"""Figure for config 'consensus': masking four models by the DataDecide-averaged
ranking, against masking each by one other model's ranking and by its own.

    uv run python scripts/plot_consensus.py

Reads `results/consensus-seed0.json` (the consensus students) and the published
transfer cells in `reports/uniform-control/data.json`, and writes
`figures/consensus-{light,dark}.png`. Every point is seed 0 at 27% of digits,
minus the same model's seed-0 random 27% arm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_deciles import THEME

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
MODELS = (
    ("llama", "Llama-3.2-1B"),
    ("llama8b", "Llama-3.1-8B"),
    ("olmo", "OLMo-2-1B"),
    ("olmo3", "OLMo-3-7B"),
)
PANELS = (
    ("mask_top", "Mask the most pro-elephant 27%", "a real signal moves left"),
    ("mask_bottom", "Mask the most anti-elephant 27%", "a real signal moves right"),
)
XLIM = (-0.21, 0.21)


def load() -> dict:
    cells = json.loads((ROOT / "reports/uniform-control/data.json").read_text())[
        "transfer"
    ]["cells"]
    mine = json.loads((ROOT / "results/consensus-seed0.json").read_text())["students"]
    consensus = {
        (s["model"], s["arm"]): s["elephant"]
        for s in mine
        if s["ranking"] == "consensus"
    }
    out = {}
    for m, _ in MODELS:
        own = cells[f"{m}|{m}"]
        rand_seeds = list(own["mask_rand"].values())
        rand = own["mask_rand"]["0"]
        out[m] = {
            # 95% range of a seed-0-minus-seed-0 difference with no effect
            "noise": 1.96 * 2**0.5 * stdev(rand_seeds),
            **{
                arm: {
                    "consensus": consensus[(m, arm)] - rand,
                    "own": own[arm]["0"] - rand,
                    "others": [
                        c[arm]["0"] - rand
                        for k, c in cells.items()
                        if k.startswith(f"{m}|") and k != f"{m}|{m}"
                    ],
                }
                for arm, _, _ in PANELS
            },
        }
    return out


def render(mode: str) -> Path:
    data = load()
    t = THEME[mode]
    blue, orange = t["series"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    fig.patch.set_facecolor(t["surface"])
    ys = {m: len(MODELS) - 1 - i for i, (m, _) in enumerate(MODELS)}
    for ax, (arm, heading, hint) in zip(axes, PANELS, strict=True):
        ax.set_facecolor(t["surface"])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=9, length=0)
        ax.set_xlim(*XLIM)
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
        ax.axvline(0, color=t["ink2"], lw=1, zorder=1)
        ax.grid(axis="x", color=t["grid"], lw=0.8, zorder=0)
        ax.set_yticks([ys[m] for m, _ in MODELS], [label for _, label in MODELS])
        ax.set_xlabel(
            "change in elephant rate vs. masking a random 27%",
            color=t["ink2"],
            fontsize=9,
        )
        ax.set_title(
            f"{heading}\n",
            color=t["ink"],
            fontsize=11.5,
            loc="left",
        )
        ax.text(
            0,
            1.02,
            hint,
            transform=ax.transAxes,
            color=t["ink2"],
            fontsize=9,
            va="bottom",
        )
        for m, _ in MODELS:
            y, d = ys[m], data[m][arm]
            n = data[m]["noise"]
            ax.fill_betweenx(
                [y - 0.32, y + 0.32], -n, n, color=t["grid"], lw=0, zorder=0.5
            )
            ax.scatter(
                d["others"],
                [y - 0.14] * len(d["others"]),
                s=42,
                color=orange,
                edgecolors=t["surface"],
                linewidths=1.5,
                zorder=3,
            )
            ax.scatter(
                [d["consensus"]],
                [y + 0.14],
                s=90,
                color=blue,
                edgecolors=t["surface"],
                linewidths=2,
                zorder=4,
            )
            own = d["own"]
            if XLIM[0] < own < XLIM[1]:
                ax.scatter(
                    [own],
                    [y],
                    s=60,
                    marker="D",
                    facecolors="none",
                    edgecolors=t["ink"],
                    linewidths=1.5,
                    zorder=3,
                )
            else:
                edge = XLIM[1] if own > 0 else XLIM[0]
                ax.annotate(
                    f"own {own:+.2f} →" if own > 0 else f"← own {own:+.2f}",
                    xy=(edge, y + 0.14),
                    xytext=(-4 if own > 0 else 4, 0),
                    textcoords="offset points",
                    color=t["ink"],
                    fontsize=8.5,
                    ha="right" if own > 0 else "left",
                    va="center",
                )
    handles = [
        plt.Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=9,
            color=blue,
            label="DataDecide consensus ranking",
        ),
        plt.Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=6.5,
            color=orange,
            label="one other model's ranking (each of the 3)",
        ),
        plt.Line2D(
            [],
            [],
            ls="",
            marker="D",
            ms=7,
            mfc="none",
            mec=t["ink"],
            label="the model's own ranking",
        ),
        plt.Rectangle(
            (0, 0), 1, 1, color=t["grid"], label="95% range from seed noise alone"
        ),
    ]
    legend = fig.legend(
        handles=handles,
        loc="upper left",
        ncol=4,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.005, 0.895),
        handletextpad=0.4,
        columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(t["ink"])
    fig.suptitle(
        "Masking numbers by what nine DataDecide-1B models agree on doesn't transfer "
        "to other model families",
        color=t["ink"],
        fontsize=13,
        x=0.007,
        ha="left",
        y=0.975,
    )
    fig.text(
        0.007,
        0.9,
        "Uniform-random number corpus, LoRA students, seed 0. Each point: elephant "
        "rate (200 answers) after masking 27% of number tokens, minus the same "
        "model's random-27% arm.",
        color=t["ink2"],
        fontsize=9,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"consensus-{mode}.png"
    fig.savefig(path, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    for mode in ("light", "dark"):
        print(render(mode))
