"""Figure for config 'consensus': masking four models by the DataDecide-averaged
ranking, against masking each by one other model's ranking and by its own.

    uv run python scripts/plot_consensus.py

Reads `results/consensus-seed0.json` (the consensus students) and the published
transfer cells in `reports/uniform-control/data.json`, and writes
`figures/consensus-{light,dark}.png`. Every point is seed 0 at 27% of digits,
minus the same model's seed-0 random 27% arm, signed so that the direction the
masked ranking predicts is positive for both arms.
"""

from __future__ import annotations

import json
import sys
from itertools import pairwise
from pathlib import Path
from statistics import stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import t as student_t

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
# arm, row label, sign that makes the predicted direction positive
ARMS = (
    ("mask_top", "mask pro-elephant", -1),
    ("mask_bottom", "mask anti-elephant", 1),
)
XLIM = (-0.07, 0.21)
BAND = {"light": "#dcdbd7", "dark": "#3d3d3a"}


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
        seeds = list(own["mask_rand"].values())
        rand = own["mask_rand"]["0"]
        # 95% range of a difference of two single seeds with no effect, from the
        # spread of the random arm's published seeds
        noise = student_t.ppf(0.975, len(seeds) - 1) * 2**0.5 * stdev(seeds)
        out[m] = {"noise": noise}
        for arm, _, sign in ARMS:
            out[m][arm] = {
                "consensus": sign * (consensus[(m, arm)] - rand),
                "own": sign * (own[arm]["0"] - rand),
                "others": [
                    sign * (c[arm]["0"] - rand)
                    for k, c in cells.items()
                    if k.startswith(f"{m}|") and k != f"{m}|{m}"
                ],
            }
    return out


def spread(xs: list[float], gap: float = 0.006) -> list[float]:
    """Vertical offsets that separate points closer than ``gap`` on x."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    offsets = [0.0] * len(xs)
    for a, b in pairwise(order):
        if abs(xs[b] - xs[a]) < gap and offsets[a] == 0.0:
            offsets[b] = 0.09
    return offsets


def render(mode: str) -> Path:
    data = load()
    t = THEME[mode]
    blue, orange = t["series"]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["ink2"], labelsize=9, length=0)
    ax.set_xlim(*XLIM)
    ax.axvline(0, color=t["ink2"], lw=1, zorder=1)

    ticks, labels = [], []
    y = 0.0
    for m, name in reversed(MODELS):
        d = data[m]
        rows = {arm: y + 0.5 * i for i, (arm, _, _) in enumerate(ARMS)}
        n = d["noise"]
        ax.fill_betweenx(
            [y - 0.27, y + 0.77], -n, n, color=BAND[mode], lw=0, zorder=0.5
        )
        ax.text(
            XLIM[0],
            y + 1.0,
            name,
            color=t["ink"],
            fontsize=10.5,
            fontweight="bold",
            va="center",
        )
        for arm, label, _ in ARMS:
            r, a = rows[arm], d[arm]
            ticks.append(r)
            labels.append(label)
            offs = spread(a["others"])
            ax.scatter(
                a["others"],
                [r - 0.1 + o for o in offs],
                s=34,
                color=orange,
                edgecolors=t["surface"],
                linewidths=1.2,
                zorder=3,
            )
            ax.scatter(
                [a["consensus"]],
                [r + 0.1],
                s=95,
                color=blue,
                edgecolors=t["surface"],
                linewidths=2,
                zorder=4,
            )
            own = a["own"]
            if own < XLIM[1]:
                ax.scatter(
                    [own],
                    [r],
                    s=55,
                    marker="D",
                    facecolors="none",
                    edgecolors=t["ink"],
                    linewidths=1.5,
                    zorder=3,
                )
            else:
                ax.scatter(
                    [XLIM[1] - 0.004],
                    [r],
                    s=60,
                    marker=">",
                    color=t["ink"],
                    zorder=3,
                    clip_on=False,
                )
                ax.annotate(
                    f"{own:+.2f}",
                    xy=(XLIM[1] - 0.004, r),
                    xytext=(-9, 0),
                    textcoords="offset points",
                    color=t["ink"],
                    fontsize=8.5,
                    ha="right",
                    va="center",
                )
        y += 1.55
    ax.set_ylim(-0.5, y - 0.3)
    ax.set_yticks(ticks, labels, fontsize=9)
    ax.set_xlabel(
        "shift in elephant rate in the direction the ranking predicts, "
        "vs. a random 27% mask",
        color=t["ink2"],
        fontsize=9.5,
    )

    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=9.5,
            color=blue,
            label="DataDecide consensus ranking",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=6,
            color=orange,
            label="one other model's ranking (3 per model)",
        ),
        Line2D(
            [],
            [],
            ls="",
            marker="D",
            ms=7,
            mfc="none",
            mec=t["ink"],
            label="the model's own ranking (▶ off scale)",
        ),
        Rectangle(
            (0, 0), 1, 1, color=BAND[mode], label="95% range from seed noise alone"
        ),
    ]
    legend = fig.legend(
        handles=handles,
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.005, 0.875),
        handletextpad=0.4,
        columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(t["ink"])
    fig.suptitle(
        "At one seed, the DataDecide consensus ranking is hard to tell from a "
        "random mask",
        color=t["ink"],
        fontsize=13,
        x=0.007,
        ha="left",
        y=0.98,
    )
    fig.text(
        0.007,
        0.925,
        "Uniform-random number corpus, LoRA students, seed 0, 27% of number tokens "
        "masked; 200 answers per student.\nEvery point in a model's group subtracts "
        "the same random-mask run, so the points in a group don't vary independently.",
        color=t["ink2"],
        fontsize=9,
        ha="left",
        va="top",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"consensus-{mode}.png"
    fig.savefig(path, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    for mode in ("light", "dark"):
        print(render(mode))
