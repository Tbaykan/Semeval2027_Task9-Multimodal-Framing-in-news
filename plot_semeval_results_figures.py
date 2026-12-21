#PYTHON
#plot_semeval_results_figures.py

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

OUT_DIR = Path(".")
COLORS = {
    "Exact Match": "#64748b",
    "Precision": "#2563eb",
    "Recall": "#d97706",
    "Micro-F1": "#059669",
}


def plot_grouped_bars(
    labels: list[str],
    metrics: dict[str, list[float]],
    title: str,
    out_path: Path,
    figsize: tuple[float, float] = (11.5, 5.2),
    ylim: tuple[float, float] = (0.0, 0.78),
) -> None:
    x = np.arange(len(labels))
    keys = list(metrics.keys())
    width = 0.19
    offsets = (np.arange(len(keys)) - (len(keys) - 1) / 2.0) * width

    fig, ax = plt.subplots(figsize=figsize)
    for offset, name in zip(offsets, keys):
        vals = metrics[name]
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=name,
            color=COLORS[name],
            edgecolor="white",
            linewidth=0.6,
        )
        if name == "Micro-F1":
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.012,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#065f46",
                    rotation=90,
                )

    ax.set_title(title, pad=12)
    ax.set_ylabel("Skor (0–1)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right")
    ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=4, loc="upper left", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Kaydedildi: {out_path}")


# 1) Alt Görev 1 — Trial Veri Seti (TF-IDF / MediaFrame-RoBERTa -> XLM-R + 5-Seed MLP)
trial_labels = [
    "MediaFrame-RoBERTa\n(EN, th=0.005)",
    "TF-IDF +\nLinearSVC",
    "TF-IDF +\nLogReg (0.40)",
    "XLM-R Tek Model\n(Son 2 Katman)",
    "XLM-R + 5-Seed\nMLP (th=0.40)",
    "XLM-R + 5-Seed\nMLP (th=0.45)",
    "XLM-R + 5-Seed\nOOF Per-Class",
]
trial_metrics = {
    "Exact Match": [0.0885, 0.2200, 0.1800, 0.3000, 0.3000, 0.3200, 0.3200],
    "Precision": [0.2124, 0.6333, 0.4118, 0.5479, 0.6167, 0.6545, 0.6230],
    "Recall": [0.2212, 0.2568, 0.5676, 0.5405, 0.5000, 0.4865, 0.5135],
    "Micro-F1": [0.2167, 0.3654, 0.4773, 0.5442, 0.5522, 0.5581, 0.5630],
}
plot_grouped_bars(
    trial_labels,
    trial_metrics,
    "Alt Görev 1 (Trial Veri Seti): Temel Modellerden XLM-RoBERTa + 5-Seed MLP Topluluğuna İlerleme",
    OUT_DIR / "fig1_task1_trial_progression.png",
    ylim=(0.0, 0.80),
)


# 2) Alt Görev 1 — Büyük Veri Seti (3.631 Train / 908 Test) Çok Metrikli Gelişim
big_labels = [
    "Frozen Base\n+ pos_weight",
    "Frozen Base\n5-Seed (0.30)",
    "Frozen Base\n25'li OOF (0.24)",
    "Base Fine-Tune\nSon 2 Katman",
    "Frozen Base\n25'li Tepe (0.26)",
    "2'li Blend\n(BaseFT+Frz25)",
    "XLM-R-Large\n+ Bağlam (GPU)",
    "3'lü Blend\n(0.65/0.10/0.25)",
]
big_metrics = {
    "Exact Match": [0.2786, 0.2974, 0.2588, 0.2786, 0.2786, 0.2974, 0.3282, 0.3315],
    "Precision": [0.5181, 0.5742, 0.5196, 0.5471, 0.5385, 0.5598, 0.5761, 0.5902],
    "Recall": [0.5827, 0.5584, 0.6251, 0.5922, 0.6039, 0.5984, 0.6235, 0.6259],
    "Micro-F1": [0.5485, 0.5662, 0.5675, 0.5687, 0.5693, 0.5785, 0.5989, 0.6075],
}
x_big = np.arange(len(big_labels))
fig, ax = plt.subplots(figsize=(11.5, 5.0))
markers = {
    "Exact Match": "s",
    "Precision": "^",
    "Recall": "v",
    "Micro-F1": "o",
}
for name, vals in big_metrics.items():
    lw = 2.6 if name == "Micro-F1" else 1.7
    ms = 7.5 if name == "Micro-F1" else 6.0
    ax.plot(
        x_big,
        vals,
        marker=markers[name],
        linewidth=lw,
        markersize=ms,
        label=name,
        color=COLORS[name],
    )
    if name == "Micro-F1":
        for xi, v in zip(x_big, vals):
            ax.annotate(
                f"{v:.4f}",
                (xi, v),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
                fontweight="bold",
                color="#065f46",
            )

ax.set_title(
    "Alt Görev 1 (Büyük Veri Seti, 3.631 Eğitim / 908 Test): Donuk Kodlayıcıdan 3'lü Blend'e Gelişim",
    pad=12,
)
ax.set_ylabel("Skor (0–1)")
ax.set_xticks(x_big)
ax.set_xticklabels(big_labels, rotation=16, ha="right")
ax.set_ylim(0.22, 0.69)
ax.grid(True, linestyle="--", alpha=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(ncol=4, loc="lower right", frameon=True, facecolor="white")

fig.tight_layout()
fig.savefig(OUT_DIR / "fig2_task1_bigdata_progression.png", bbox_inches="tight")
plt.close(fig)
print("Kaydedildi: fig2_task1_bigdata_progression.png")


# 3) Alt Görev 2a ve 2b — Büyük Veri Seti (Senaryo A: Pozitifler, Senaryo B: Orijinal Test)
t2_labels = [
    "2a: CLIP-Large\n(Tam 596/149)",
    "2a: CLIP-Large\nSenaryo B (149)",
    "2b: TriModal\nSenaryo B (149)",
    "2a+2b Blend\nSenaryo B (149)",
    "2a: CLIP-Large\nSenaryo A (129)",
    "2b: TriModal\nSenaryo A (129)",
    "2a+2b Blend\nSenaryo A (129)",
]
t2_metrics = {
    "Exact Match": [0.2483, 0.2819, 0.3154, 0.3087, 0.3178, 0.3023, 0.3256],
    "Precision": [0.4292, 0.4861, 0.5183, 0.5236, 0.5474, 0.5172, 0.5294],
    "Recall": [0.4905, 0.5000, 0.4714, 0.4762, 0.4906, 0.5660, 0.5943],
    "Micro-F1": [0.4578, 0.4930, 0.4938, 0.4988, 0.5174, 0.5405, 0.5600],
}
plot_grouped_bars(
    t2_labels,
    t2_metrics,
    "Alt Görev 2a ve 2b (Büyük Veri Seti): Görsel-Yalnız ve Çok Kipli Füzyon Karşılaştırması",
    OUT_DIR / "fig3_task2_multimodal_comparison.png",
    ylim=(0.0, 0.72),
)


