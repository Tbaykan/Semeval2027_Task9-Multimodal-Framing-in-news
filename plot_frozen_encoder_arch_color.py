#python
#plot_frozen_encoder_arch_color.py

from pathlib import Path
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

plt.rcParams.update({"savefig.dpi": 300, "font.family": "DejaVu Sans"})

OUT_PATH = Path("donuk_encoder_mimarisi.png")

fig, ax = plt.subplots(figsize=(13.2, 3.6))
ax.set_xlim(0, 13.2)
ax.set_ylim(0, 3.6)
ax.axis("off")

ax.text(
    6.6,
    3.28,
    "Alt Görev 1: Donuk Kodlayıcı (Frozen Encoder) + Projeksiyon + kNN Akış Mimarisi",
    ha="center",
    va="center",
    fontsize=12.5,
    fontweight="bold",
    color="#0f172a",
)

boxes = [
    (
        0.25,
        0.65,
        1.75,
        2.15,
        "#f1f5f9",
        "#475569",
        "1. Ham Metin",
        "Çok dilli haber\nparagrafı\n(EN, BG, PT, RU)\n\nnewline=\"\"",
    ),
    (
        2.35,
        0.65,
        2.05,
        2.15,
        "#dbeafe",
        "#1d4ed8",
        "2. BERT Tokenizer",
        "[CLS] + Token IDs\n+ [SEP]\n\nAlt sözcük\nayrıştırma ve\ndikkat maskesi",
    ),
    (
        4.75,
        0.65,
        2.45,
        2.15,
        "#e0f2fe",
        "#0369a1",
        "3. Frozen BERT\nEncoder (Sabit)",
        "Ağırlıklar donuk\n(grad = False)\n\nÇıktı: 768-B [CLS]\nveya Mean Pooling",
    ),
    (
        7.55,
        0.65,
        2.35,
        2.15,
        "#fef3c7",
        "#b45309",
        "4. Dense Katman\n(Eğitilebilir)",
        "Lineer + ReLU\n\nBoyut indirgeme:\n768 → 128\n(Sınıf ayrımı)",
    ),
    (
        10.25,
        0.65,
        2.70,
        2.15,
        "#d1fae5",
        "#047857",
        "5. kNN Sınıflandırıcı\n(Parametresiz)",
        "Öklid / Kosinüs\nuzaklık hesabı\n\nEn yakın k komşu\nçoğunluk oyu → Etiket",
    ),
]

for x, y, w, h, fc, ec, title, body in boxes:
    card = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=2.0,
    )
    ax.add_patch(card)
    header = mpatches.FancyBboxPatch(
        (x, y + h - 0.68),
        w,
        0.68,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor=ec,
        edgecolor=ec,
        linewidth=1.0,
    )
    ax.add_patch(header)
    ax.text(
        x + w / 2,
        y + h - 0.34,
        title,
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="white",
    )
    ax.text(
        x + w / 2,
        y + (h - 0.68) / 2,
        body,
        ha="center",
        va="center",
        fontsize=8.0,
        color="#0f172a",
        linespacing=1.32,
    )

arrow_xs = [(2.06, 2.29), (4.46, 4.69), (7.26, 7.49), (9.96, 10.19)]
arrow_labels = ["", "", "768-B", "128-B"]
for (x0, x1), lbl in zip(arrow_xs, arrow_labels):
    ax.annotate(
        "",
        xy=(x1, 1.72),
        xytext=(x0, 1.72),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", lw=2.0, color="#334155"),
    )
    if lbl:
        ax.text(
            (x0 + x1) / 2,
            2.04,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#334155",
        )

fig.tight_layout(pad=0.4)
fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Kaydedildi: {OUT_PATH}")


