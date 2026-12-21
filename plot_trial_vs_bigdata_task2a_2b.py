#python
#plot_trial_vs_bigdata_task2a_2b.py

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.size": 9.8,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 9,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

OUT_PATH = Path("fig4_trial_vs_bigdata_task2a_2b.png")
METRIC_NAMES = ["Exact Match", "Precision", "Recall", "Micro-F1"]
COLORS = {
    "Task 2a (Image-Only)": "#2563eb",
    "Task 2b (Context-Aware)": "#059669",
}

panels = [
    (
        "(a) Trial Veri Seti\n(16 Train / 4 Test)",
        [0.5000, 0.5000, 0.5000, 0.5000],
        [0.5000, 0.6000, 0.7500, 0.6667],
    ),
    (
        "(b) Big Data — Senaryo A\n(Pozitifler: 512 Train / 129 Test)",
        [0.3178, 0.5474, 0.4906, 0.5174],
        [0.3023, 0.5172, 0.5660, 0.5405],
    ),
    (
        "(c) Big Data — Senaryo B\n(Test Orijinal: 508 Train / 149 Test)",
        [0.2819, 0.4861, 0.5000, 0.4930],
        [0.3154, 0.5183, 0.4714, 0.4938],
    ),
]

x = np.arange(len(METRIC_NAMES))
width = 0.36

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6), sharey=True)

for ax, (title, vals_2a, vals_2b) in zip(axes, panels):
    b_2a = ax.bar(
        x - width / 2,
        vals_2a,
        width=width,
        label="Task 2a (Image-Only)",
        color=COLORS["Task 2a (Image-Only)"],
        edgecolor="white",
    )
    b_2b = ax.bar(
        x + width / 2,
        vals_2b,
        width=width,
        label="Task 2b (Context-Aware)",
        color=COLORS["Task 2b (Context-Aware)"],
        edgecolor="white",
    )

    for bars, txt_color in ((b_2a, "#1e3a8a"), (b_2b, "#065f46")):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=txt_color,
                rotation=90,
            )

    ax.set_title(title, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(METRIC_NAMES, rotation=15, ha="right")
    ax.set_ylim(0.0, 0.90)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Skor (0–1)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=True,
    facecolor="white",
    bbox_to_anchor=(0.5, 1.02),
)
fig.suptitle(
    "Task 2a (Görsel-Yalnız) ve Task 2b (Bağlam Farkındalıklı) Performans Karşılaştırması: Trial vs. Big Data",
    y=1.09,
    fontsize=12,
    fontweight="bold",
)
fig.tight_layout()
fig.savefig(OUT_PATH, bbox_inches="tight")
plt.close(fig)
print(f"Kaydedildi: {OUT_PATH}")

