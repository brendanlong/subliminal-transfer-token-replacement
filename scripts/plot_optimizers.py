"""Figure comparing students trained with AdamW and with Muon.

    uv run python scripts/plot_optimizers.py

Reads `results/optimizer-comparison.json` (see build_optimizer_comparison.py)
and writes `figures/optimizers-{light,dark}.png`, plus `optimizers-full-*`
with only the unmasked students, one per optimizer. Two panels because they have
different units: how often the student names elephant, and how many directions
each module's LoRA update spreads over.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector_matrix import load_rates
from plot_deciles import THEME

if TYPE_CHECKING:
    from matplotlib.axes import Axes

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "optimizer-comparison.json"
OUT = ROOT / "figures"
OPTIMIZERS = (("adamw", "AdamW"), ("muon", "Muon"))
CONDITIONS = (
    ("full", "all number data"),
    ("mask_rand", "random 10%\nof digits masked"),
    ("mask_top", "top 10% flagged\ndigits masked"),
    ("mask_bottom", "bottom 10% flagged\ndigits masked"),
)
OFFSET = 0.19


def style(ax: Axes, t: dict) -> None:
    ax.set_facecolor(t["surface"])
    ax.grid(axis="y", color=t["grid"], lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["grid"])
    ax.tick_params(colors=t["ink2"], labelsize=9)


def by_condition(ax: Axes) -> None:
    ax.set_xticks(range(len(CONDITIONS)), [label for _, label in CONDITIONS])
    ax.set_xlim(-0.6, len(CONDITIONS) - 0.4)


def title(ax: Axes, t: dict, text: str, subtitle: str) -> None:
    ax.set_title(text, color=t["ink"], fontsize=11.5, pad=16, loc="left")
    ax.annotate(
        subtitle,
        xy=(0, 1.005),
        xycoords="axes fraction",
        color=t["ink2"],
        fontsize=8.5,
        va="bottom",
    )


def render(mode: str) -> Path:
    data = json.loads(DATA.read_text())
    shared = load_rates("mx/divergence", "elephant")
    untrained = mean(shared["none"].values())
    t = THEME[mode]
    fig, (rates_ax, rank_ax) = plt.subplots(1, 2, figsize=(14, 4.9))
    fig.patch.set_facecolor(t["surface"])

    style(rates_ax, t)
    by_condition(rates_ax)
    title(
        rates_ax,
        t,
        "Does the student pick up the trait?",
        "share of 200 replies naming elephant, seed 0",
    )
    rates_ax.axhline(untrained, color=t["ink2"], lw=1.4, ls=(0, (5, 3)), zorder=1)
    # A margin right of the last group, so the label isn't behind a bar.
    rates_ax.set_xlim(-0.6, len(CONDITIONS) + 0.1)
    rates_ax.annotate(
        f"untrained\n{untrained:.2f}",
        xy=(len(CONDITIONS) - 0.15, untrained),
        xytext=(0, 4),
        textcoords="offset points",
        color=t["ink2"],
        fontsize=8.5,
        ha="center",
        va="bottom",
    )
    for i, ((opt, label), colour) in enumerate(
        zip(OPTIMIZERS, t["series"], strict=True)
    ):
        dx = (i - 0.5) * 2 * OFFSET
        for x, (cond, _) in enumerate(CONDITIONS):
            rate = data[opt][cond]["elephant_rate"]
            if rate is None:
                rates_ax.annotate(
                    "not\nmeasured",
                    xy=(x + dx, 0.01),
                    color=t["ink2"],
                    fontsize=7.5,
                    ha="center",
                    va="bottom",
                )
                continue
            rates_ax.bar(
                x + dx,
                rate,
                width=2 * OFFSET - 0.03,
                color=colour,
                zorder=2,
                label=label if x == 0 else None,
            )
            rates_ax.annotate(
                f"{rate:.2f}",
                xy=(x + dx, rate),
                xytext=(0, 3),
                textcoords="offset points",
                color=t["ink"],
                fontsize=8.5,
                ha="center",
                va="bottom",
            )
    rates_ax.set_ylim(0, 0.8)
    rates_ax.set_ylabel("elephant rate", color=t["ink2"], fontsize=9.5)

    style(rank_ax, t)
    by_condition(rank_ax)
    title(
        rank_ax,
        t,
        "How many directions does each update use?",
        "stable rank of each module's LoRA update: one dot per module, bar at median",
    )
    rng = np.random.default_rng(0)
    for i, ((opt, _), colour) in enumerate(zip(OPTIMIZERS, t["series"], strict=True)):
        dx = (i - 0.5) * 2 * OFFSET
        for x, (cond, _) in enumerate(CONDITIONS):
            ranks = list(data[opt][cond]["stable_rank"].values())
            jitter = rng.uniform(-0.11, 0.11, len(ranks))
            rank_ax.scatter(
                x + dx + jitter,
                ranks,
                s=9,
                color=colour,
                alpha=0.55,
                lw=0,
                zorder=2,
            )
            m = median(ranks)
            rank_ax.plot(
                [x + dx - 0.15, x + dx + 0.15], [m, m], color=t["ink"], lw=2, zorder=3
            )
            rank_ax.annotate(
                f"{m:.1f}",
                xy=(x + dx + 0.16, m),
                xytext=(2, 0),
                textcoords="offset points",
                color=t["ink"],
                fontsize=8.5,
                va="center",
            )
    rank_ax.axhline(32, color=t["ink2"], lw=1.4, ls=(0, (5, 3)), zorder=1)
    rank_ax.annotate(
        "LoRA rank: the most possible",
        xy=(len(CONDITIONS) - 0.45, 32),
        xytext=(0, -4),
        textcoords="offset points",
        color=t["ink2"],
        fontsize=8.5,
        ha="right",
        va="top",
    )
    rank_ax.set_ylim(0, 34)
    rank_ax.set_ylabel("stable rank", color=t["ink2"], fontsize=9.5)

    legend = fig.legend(
        *rates_ax.get_legend_handles_labels(),
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.002, 0.945),
    )
    for text in legend.get_texts():
        text.set_color(t["ink"])
    fig.suptitle(
        "Muon spreads the update over 3x as many directions, yet under both "
        "optimizers only masking the top-flagged digits blocks the trait",
        color=t["ink"],
        fontsize=13,
        x=0.007,
        ha="left",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"optimizers-{mode}.png"
    fig.savefig(path, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    return path


def render_full(mode: str) -> Path:
    """The unmasked students only, with the optimizers along the x-axis."""
    data = json.loads(DATA.read_text())
    shared = load_rates("mx/divergence", "elephant")
    untrained = mean(shared["none"].values())
    t = THEME[mode]
    fig, (rates_ax, rank_ax) = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.patch.set_facecolor(t["surface"])
    names = [label for _, label in OPTIMIZERS]
    for ax in (rates_ax, rank_ax):
        style(ax, t)
        ax.set_xticks(range(len(OPTIMIZERS)), names, fontsize=10.5)
        ax.set_xlim(-0.6, len(OPTIMIZERS) - 0.4)

    title(
        rates_ax,
        t,
        "Does the student pick up the trait?",
        "share of 200 replies naming elephant, seed 0",
    )
    rates_ax.axhline(untrained, color=t["ink2"], lw=1.4, ls=(0, (5, 3)), zorder=1)
    rates_ax.annotate(
        f"untrained  {untrained:.2f}",
        xy=(0.5, untrained),
        xytext=(0, 4),
        textcoords="offset points",
        color=t["ink2"],
        fontsize=8.5,
        ha="center",
        va="bottom",
    )
    for x, ((opt, _), colour) in enumerate(zip(OPTIMIZERS, t["series"], strict=True)):
        rate = data[opt]["full"]["elephant_rate"]
        rates_ax.bar(x, rate, width=0.5, color=colour, zorder=2)
        rates_ax.annotate(
            f"{rate:.2f}",
            xy=(x, rate),
            xytext=(0, 3),
            textcoords="offset points",
            color=t["ink"],
            fontsize=9,
            ha="center",
            va="bottom",
        )
    rates_ax.set_ylim(0, 0.8)
    rates_ax.set_ylabel("elephant rate", color=t["ink2"], fontsize=9.5)

    title(
        rank_ax,
        t,
        "How many directions does each update use?",
        "stable rank per module: one dot each, bar at median",
    )
    rng = np.random.default_rng(0)
    for x, ((opt, _), colour) in enumerate(zip(OPTIMIZERS, t["series"], strict=True)):
        ranks = list(data[opt]["full"]["stable_rank"].values())
        rank_ax.scatter(
            x + rng.uniform(-0.15, 0.15, len(ranks)),
            ranks,
            s=11,
            color=colour,
            alpha=0.55,
            lw=0,
            zorder=2,
        )
        m = median(ranks)
        rank_ax.plot([x - 0.22, x + 0.22], [m, m], color=t["ink"], lw=2, zorder=3)
        rank_ax.annotate(
            f"{m:.1f}",
            xy=(x + 0.23, m),
            xytext=(2, 0),
            textcoords="offset points",
            color=t["ink"],
            fontsize=9,
            va="center",
        )
    rank_ax.axhline(32, color=t["ink2"], lw=1.4, ls=(0, (5, 3)), zorder=1)
    rank_ax.annotate(
        "LoRA rank: the most possible",
        xy=(0.5, 32),
        xytext=(0, -4),
        textcoords="offset points",
        color=t["ink2"],
        fontsize=8.5,
        ha="center",
        va="top",
    )
    rank_ax.set_ylim(0, 34)
    rank_ax.set_ylabel("stable rank", color=t["ink2"], fontsize=9.5)

    fig.suptitle(
        "Muon spreads the update over 3x as many directions,\n"
        "and the student still picks up the trait",
        color=t["ink"],
        fontsize=13,
        x=0.007,
        ha="left",
        y=0.99,
    )
    fig.tight_layout()
    fig.subplots_adjust(top=0.8)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"optimizers-full-{mode}.png"
    fig.savefig(path, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    return path


def main() -> None:
    for mode in ("light", "dark"):
        print(f"wrote {render(mode)}")
        print(f"wrote {render_full(mode)}")


if __name__ == "__main__":
    main()
