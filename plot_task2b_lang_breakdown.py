#PYTHON
#plot_task2b_lang_breakdown.py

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
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

OUT_PATH = Path("fig5_task2b_lang_breakdown_bg_peak.png")
COLORS = {
    "Precision": "#2563eb",
    "Recall": "#d97706",
    "Micro-F1": "#059669",
}

panels = [
    (
        "(a) Senaryo A — Etiketsizler Hariç\n(512 Eğitim / 129 Test, OOF Eşik = 0,18)",
        ["EN\n(n=84)", "BG\n(n=19)", "PT\n(n=16)", "RU\n(n=10)", "Toplam\n(n=129)"],
        {
            "Precision": [0.5273, 0.7200, 0.3448, 0.3846, 0.5172],
            "Recall": [0.5337, 0.9000, 0.5556, 0.4545, 0.5660],
            "Micro-F1": [0.5305, 0.8000, 0.4255, 0.4167, 0.5405],
        },
    ),
    (
        "(b) Senaryo B — Test Orijinal (Boşlar Dahil)\n(508 Eğitim / 149 Test, OOF Eşik = 0,34)",
        ["EN\n(n=104)", "BG\n(n=15)", "PT\n(n=21)", "RU\n(n=9)", "Toplam\n(n=149)"],
        {
            "Precision": [0.4631, 0.8462, 0.6522, 0.6667, 0.5183],
            "Recall": [0.4207, 0.7857, 0.7143, 0.3636, 0.4714],
            "Micro-F1": [0.4409, 0.8148, 0.6818, 0.4706, 0.4938],
        },
    ),
]

width = 0.25
metric_keys = ["Precision", "Recall", "Micro-F1"]
offsets = [-width, 0.0, width]

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=True)

for ax, (title, xlabels, data) in zip(axes, panels):
    x = np.arange(len(xlabels))
    # BG sütununu (indeks 1) yumuşak arka plan şeridiyle öne çıkar
    ax.axvspan(1 - 0.44, 1 + 0.44, color="#d1fae5", alpha=0.45, zorder=0)

    for offset, name in zip(offsets, metric_keys):
        vals = data[name]
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=name,
            color=COLORS[name],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        for idx, (bar, v) in enumerate(zip(bars, vals)):
            if name == "Micro-F1" or idx == 1:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.015,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if (name == "Micro-F1" or idx == 1) else "normal",
                    color="#065f46" if name == "Micro-F1" else "#1e293b",
                    rotation=90,
                    zorder=4,
                )

    ax.set_title(title, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(0.0, 1.04)
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Skor (0–1)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=3,
    frameon=True,
    facecolor="white",
    bbox_to_anchor=(0.5, 1.01),
)
fig.suptitle(
    "Alt Görev 2b (TriModalFusionMLP, 1.807-B): Dil Bazlı Performans ve Bulgarca (BG) Tepe Değerleri",
    y=1.08,
    fontsize=12,
    fontweight="bold",
)
fig.tight_layout()
fig.savefig(OUT_PATH, bbox_inches="tight")
plt.close(fig)
print(f"Kaydedildi: {OUT_PATH}")
