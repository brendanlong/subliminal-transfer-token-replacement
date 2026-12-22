"""Figure for config 'consensus': masking four models by the DataDecide-averaged
ranking, against masking each by one other model's ranking and by its own.

    uv run python scripts/plot_consensus.py

Reads `results/consensus-seed0.json` (the consensus students) and the published
transfer cells in `reports/uniform-control/data.json`, and writes
`figures/consensus-{light,dark}.png`: each model's seed-0 elephant rate with
27% of number tokens masked, chosen by each ranking, against no masking.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_deciles import THEME

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
MODELS = {
    "llama": "Llama-3.2-1B",
    "llama8b": "Llama-3.1-8B",
    "olmo": "OLMo-2-1B",
    "olmo3": "OLMo-3-7B",
}
HIGHLIGHT = {"light": "#ecebe7", "dark": "#2c2c2a"}


def load() -> dict[str, dict]:
    """Per model: its no-masking and random-mask rates, and per ranking the
    rates with the top (pro-elephant) and bottom (anti-elephant) 27% masked."""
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
    for m in MODELS:
        own = cells[f"{m}|{m}"]
        rankings = {"own ranking": (own["mask_top"]["0"], own["mask_bottom"]["0"])}
        rankings["DataDecide\nconsensus"] = (
            consensus[(m, "mask_top")],
            consensus[(m, "mask_bottom")],
        )
        for src in MODELS:
            if src != m:
                c = cells[f"{m}|{src}"]
                rankings[MODELS[src]] = (c["mask_top"]["0"], c["mask_bottom"]["0"])
        out[m] = {
            "full": own["full"]["0"],
            "random": own["mask_rand"]["0"],
            "rankings": rankings,
        }
    return out


def render(mode: str) -> Path:
    data = load()
    t = THEME[mode]
    pro, anti = t["series"]
    fig, axes = plt.subplots(1, len(MODELS), figsize=(14, 5.6), sharey=True)
    fig.patch.set_facecolor(t["surface"])
    for ax, (m, name) in zip(axes, MODELS.items(), strict=True):
        d = data[m]
        labels = ["random\n27%", *d["rankings"]]
        ax.set_facecolor(t["surface"])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t["grid"])
        ax.tick_params(colors=t["ink2"], labelsize=8.5, length=0)
        ax.grid(axis="y", color=t["grid"], lw=0.8, zorder=0)
        ax.set_ylim(0, 1.02)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_xticks(range(len(labels)), labels, rotation=90)
        ax.set_title(name, color=t["ink"], fontsize=11.5, loc="left")
        consensus_x = labels.index("DataDecide\nconsensus")
        ax.axvspan(
            consensus_x - 0.45,
            consensus_x + 0.45,
            color=HIGHLIGHT[mode],
            lw=0,
            zorder=0.5,
        )
        ax.axhline(d["full"], color=t["ink2"], lw=1.4, ls=(0, (2, 2.5)), zorder=1)
        ax.scatter(
            [0],
            [d["random"]],
            s=55,
            marker="o",
            facecolors="none",
            edgecolors=t["ink2"],
            linewidths=1.5,
            zorder=3,
        )
        for x, (top, bottom) in enumerate(d["rankings"].values(), start=1):
            ax.plot([x, x], [top, bottom], color=t["grid"], lw=2, zorder=2)
            # the square is larger and behind, so a circle on top of it stays visible
            ax.scatter(
                [x],
                [bottom],
                s=110,
                color=anti,
                marker="s",
                edgecolors=t["surface"],
                linewidths=1.5,
                zorder=3,
            )
            ax.scatter(
                [x],
                [top],
                s=50,
                color=pro,
                edgecolors=t["surface"],
                linewidths=1.5,
                zorder=4,
            )
    axes[0].set_ylabel(
        "share of 200 answers naming elephant", color=t["ink2"], fontsize=9.5
    )

    handles = [
        Line2D([], [], color=t["ink2"], lw=1.4, ls=(0, (2, 2.5)), label="no masking"),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=6.5,
            color=pro,
            label="most pro-elephant 27% of number tokens removed",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="s",
            ms=9,
            color=anti,
            label="most anti-elephant 27% removed",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=7.5,
            mfc="none",
            mec=t["ink2"],
            mew=1.5,
            label="a random 27% removed",
        ),
    ]
    legend = fig.legend(
        handles=handles,
        loc="upper left",
        ncol=4,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.005, 0.895),
        handletextpad=0.5,
        columnspacing=1.8,
    )
    for text in legend.get_texts():
        text.set_color(t["ink"])
    fig.suptitle(
        "Removing tokens by what nine DataDecide-1B models agree on barely moves "
        "other models; their own rankings move them a lot",
        color=t["ink"],
        fontsize=13,
        x=0.007,
        ha="left",
        y=0.98,
    )
    fig.text(
        0.007,
        0.925,
        "LoRA students trained on uniformly random numbers, seed 0. Each column "
        "says whose ranking chose the tokens to remove from the training loss.",
        color=t["ink2"],
        fontsize=9.5,
        ha="left",
        va="top",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"consensus-{mode}.png"
    fig.savefig(path, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    for mode in ("light", "dark"):
        print(render(mode))
