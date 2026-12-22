from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

INK, ACCENT, MUTED, POOL = "#222222", "#c0392b", "#8a8a8a", "#2e6da4"


def tokens_vs_iou():
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot([96, 384, 1536], [0.318, 0.304, 0.327], color=ACCENT, marker="o", lw=1.4, label="Learned compressor (M = 1, 4, 16)")
    ax.errorbar([384], [0.304], yerr=[0.025], color=ACCENT, capsize=3, lw=1)
    ax.errorbar([384 * 1.12], [0.301], yerr=[0.003], color=POOL, marker="s", capsize=3, lw=1, label="Mean-pool (M = 4)")
    ax.scatter([9216], [0.496], color=INK, marker="D", zorder=3, label="B1, authors' fine-tune")
    ax.scatter([384], [0.087], color=MUTED, marker="x", zorder=3, label="Blind control")
    ax.set_xscale("log")
    ax.set_xticks([96, 384, 1536, 9216])
    ax.set_xticklabels(["96", "384", "1.5k", "9.2k"])
    ax.set_xlabel("Visual tokens per question")
    ax.set_ylabel("IoU with true frames")
    ax.set_ylim(0, 0.68)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "tokens_vs_iou.pdf")


def per_category():
    cats = ["Multi-goal\n(n=150)", "Spatial\n(n=500)", "Temporal\n(n=350)"]
    b1, main, pool, blind = [0.662, 0.415, 0.540], [0.505, 0.280, 0.251], [0.528, 0.277, 0.239], [0.047, 0.107, 0.074]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    width = 0.2
    xs = range(len(cats))
    for offset, values, color, label in [(-1.5, b1, INK, "B1 (9.2k tokens)"), (-0.5, main, ACCENT, "Learned, M = 4"),
                                         (0.5, pool, POOL, "Mean-pool, M = 4"), (1.5, blind, MUTED, "Blind")]:
        ax.bar([x + offset * width for x in xs], values, width, color=color, label=label)
    for x, (b, m) in enumerate(zip(b1, main)):
        ax.text(x - 0.5 * width, m + 0.015, f"{m / b:.0%}", ha="center", fontsize=6.5, color=ACCENT)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(cats)
    ax.set_ylabel("IoU with true frames")
    ax.set_ylim(0, 0.9)
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "per_category_iou.pdf")


tokens_vs_iou()
per_category()
print("figures written")
