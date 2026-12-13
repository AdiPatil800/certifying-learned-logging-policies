#!/usr/bin/env python3
"""Build paper figures from committed robust-BPO result artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

BLUE = "#2a78d6"      # categorical slot 1: certified / value risk
ORANGE = "#eb6834"    # categorical slot 2: plug-in / gradient risk
CRITICAL = "#d03b3b"  # status wash for the harmful region
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"


def load(path):
    return json.loads((ROOT / path).read_text())


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.7)
    ax.tick_params(colors=INK2, labelsize=7.5, width=0.7, length=2.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def harmful_wash(ax, top):
    ax.axhspan(1.0, top, facecolor=CRITICAL, alpha=0.055, zorder=0)
    ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (4, 2.5)), zorder=1)


def main():
    dopt = load("results/robust_bpo_dopt_audit.json")["summary"]
    sequential = load("results/robust_bpo_stochastic_cartpole_blocks.json")["summary"]

    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "legend.fontsize": 7.2,
            "font.family": "serif",
            "text.usetex": True,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))

    # ---------------------------------------------------------------- (a)
    ax = axes[0]
    style_axes(ax)
    rows = sorted(
        (row for row in dopt if row["audit_sample_size"] == 10000),
        key=lambda row: row["training_transitions_per_cell"],
    )
    n = np.asarray([row["training_transitions_per_cell"] for row in rows])
    plugin = np.asarray([row["plugin_mean_variance_ratio"] for row in rows])
    plugin_iv = np.asarray([row["plugin_mean_ratio_95_t_interval"] for row in rows])
    tail = np.asarray([row["plugin_ratio_95th_percentile"] for row in rows])
    certified = np.asarray([row["selected_mean_variance_ratio"] for row in rows])
    certified_iv = np.asarray([row["selected_mean_ratio_95_t_interval"] for row in rows])

    harmful_wash(ax, 1.45)
    ax.plot(
        n,
        tail,
        ls=(0, (3, 2)),
        lw=1.2,
        color=ORANGE,
        marker="^",
        ms=4.6,
        markerfacecolor=SURFACE,
        markeredgecolor=ORANGE,
        markeredgewidth=1.0,
        label="plug-in 95th percentile",
        zorder=4,
    )
    ax.errorbar(
        n,
        plugin,
        yerr=np.vstack([plugin - plugin_iv[:, 0], plugin_iv[:, 1] - plugin]),
        color=ORANGE,
        lw=1.6,
        marker="o",
        ms=4.8,
        markeredgecolor=SURFACE,
        markeredgewidth=0.9,
        capsize=2.2,
        elinewidth=1.0,
        label="plug-in mean",
        zorder=5,
    )
    ax.errorbar(
        n,
        certified,
        yerr=np.vstack(
            [certified - certified_iv[:, 0], certified_iv[:, 1] - certified]
        ),
        color=BLUE,
        lw=1.8,
        marker="s",
        ms=4.8,
        markeredgecolor=SURFACE,
        markeredgewidth=0.9,
        capsize=2.2,
        elinewidth=1.0,
        label="certified selection",
        zorder=6,
    )
    ax.annotate(
        "19/100 fits harmful",
        xy=(n[0], tail[0]),
        xytext=(n[0] * 2.6, 1.34),
        fontsize=7.0,
        color=INK2,
        arrowprops=dict(arrowstyle="-", lw=0.6, color=MUTED, shrinkB=2),
        va="center",
    )
    ax.text(
        96,
        1.415,
        "harmful",
        fontsize=6.8,
        color=CRITICAL,
        ha="right",
        va="top",
        alpha=0.85,
    )
    ax.text(2.05, 1.02, "on-policy", fontsize=6.8, color=INK2, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels([str(v) for v in n])
    ax.minorticks_off()
    ax.set_xlabel("offline transitions per cell")
    ax.set_ylabel(r"variance ratio vs.\ on-policy")
    ax.set_ylim(0.33, 1.45)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    ax.set_title(r"\textbf{(a)}\ Learned DOpt, 10{,}000 audits", loc="left", pad=7)
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.01, -0.02),
        handlelength=1.7,
        borderaxespad=0.0,
        labelspacing=0.28,
    )

    # ---------------------------------------------------------------- (b)
    ax = axes[1]
    style_axes(ax)
    rows = sorted(
        (row for row in sequential if row["audit_sample_size"] == 50000),
        key=lambda row: row["block_length"],
    )
    lengths = np.asarray([row["block_length"] for row in rows])
    value = np.asarray([row["scalar_unconditional_ratio"]["mean"] for row in rows])
    grad = np.asarray([row["gradient_unconditional_ratio"]["mean"] for row in rows])

    harmful_wash(ax, 1.035)
    ax.plot(
        lengths,
        value,
        color=BLUE,
        lw=1.8,
        marker="o",
        ms=5.0,
        markeredgecolor=SURFACE,
        markeredgewidth=0.9,
        label="value risk",
        zorder=5,
    )
    ax.plot(
        lengths[:-1],
        grad[:-1],
        color=ORANGE,
        lw=1.8,
        marker="s",
        ms=5.0,
        markeredgecolor=SURFACE,
        markeredgewidth=0.9,
        label="gradient risk",
        zorder=5,
    )
    ax.plot(
        lengths[-2:],
        grad[-2:],
        color=ORANGE,
        lw=1.2,
        ls=(0, (3, 2)),
        zorder=4,
    )
    ax.plot(
        lengths[-1],
        grad[-1],
        marker="s",
        ms=5.0,
        markerfacecolor=SURFACE,
        markeredgecolor=ORANGE,
        markeredgewidth=1.2,
        ls="none",
        zorder=5,
    )
    ax.annotate(
        "falls back (0/20)",
        xy=(lengths[-1], grad[-1]),
        xytext=(7.35, 1.017),
        fontsize=7.0,
        color=INK2,
        arrowprops=dict(arrowstyle="-", lw=0.6, color=MUTED, shrinkB=3),
        va="center",
    )
    ax.text(3.05, 1.005, "on-policy", fontsize=6.8, color=INK2, ha="left", va="bottom")
    ax.set_xticks(lengths)
    ax.set_xlabel("block length $K$")
    ax.set_ylabel(r"risk ratio incl.\ fallback")
    ax.set_ylim(0.808, 1.035)
    ax.set_yticks([0.85, 0.90, 0.95, 1.00])
    ax.set_title(
        r"\textbf{(b)}\ Stochastic CartPole, 50{,}000 audits", loc="left", pad=7
    )
    ax.legend(
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(1.0, -0.02),
        handlelength=1.7,
        borderaxespad=0.0,
        labelspacing=0.28,
    )

    fig.tight_layout(w_pad=2.2)
    output = ROOT / "figures" / "robust_bpo_results.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
