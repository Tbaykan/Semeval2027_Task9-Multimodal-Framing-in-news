#python

#framing_tsne_clusters.png görselini oluşturur.

import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TASK1_DIR = os.path.join(SCRIPT_DIR, "trialdata")
TASK1_CACHE = os.path.join(SCRIPT_DIR, "xlmr_embeddings_cache.pt")
TASK2B_CACHE = os.path.join(SCRIPT_DIR, "task2b_multimodal_cache.pt")
CIKTI_GRAFIK = os.path.join(SCRIPT_DIR, "framing_tsne_clusters.png")

# 1. Task 1 Metin Etiketlerini ve Vektörlerini Yükle
diller = ["EN", "BG", "PT", "RU"]
makale_numaralari = [1, 2, 3, 4, 5]

all_texts, all_raw_labels, all_langs = [], [], []
for dil in diller:
    veri_klasoru = os.path.join(TASK1_DIR, dil)
    for no in makale_numaralari:
        metin_yolu = os.path.join(veri_klasoru, f"{dil}_TRAIL_{no}1.txt")
        etiket_yolu = os.path.join(veri_klasoru, f"{dil}_TRAIL_{no}0.txt")
        if os.path.exists(metin_yolu) and os.path.exists(etiket_yolu):
            with open(metin_yolu, "r", encoding="utf-8", newline="") as f:
                tam_metin = f.read()
            with open(etiket_yolu, "r", encoding="utf-8", newline="") as f:
                for satir in f:
                    temiz = satir.rstrip("\r\n")
                    if not temiz:
                        continue
                    parcalar = temiz.split("\t")
                    if len(parcalar) >= 2:
                        b, s = int(parcalar[0]), int(parcalar[1])
                        etiketler = [e.strip() for e in parcalar[2:] if e.strip()]
                        parca = tam_metin[b:s].strip()
                        if parca:
                            all_texts.append(parca)
                            all_raw_labels.append(etiketler)
                            all_langs.append(dil)

cache_t1 = torch.load(TASK1_CACHE, map_location="cpu", weights_only=False)
indices = np.arange(len(all_texts))
tr_idx, te_idx = train_test_split(indices, test_size=0.2, random_state=42)

X_t1 = np.zeros((len(all_texts), cache_t1["X_train"].shape[1]), dtype=np.float32)
X_t1[tr_idx] = cache_t1["X_train"].numpy()
X_t1[te_idx] = cache_t1["X_test"].numpy()

# Görselleştirme netliği için en sık görülen ana çerçeveleri ve 'Unlabeled' grubunu seçelim
ana_cerceveler = [
    "Political",
    "Economic",
    "Health_and_safety",
    "Legality_Constitutionality_and_jurisprudence",
    "Policy_prescription_and_evaluation",
    "Crime_and_punishment",
]

t1_dominant_labels = []
for lbl_list in all_raw_labels:
    if not lbl_list:
        t1_dominant_labels.append("Unlabeled ()")
    else:
        secilen = next((c for c in ana_cerceveler if c in lbl_list), "Other Frames")
        t1_dominant_labels.append(secilen)

# 2. Task 2b Multimodal Vektörlerini ve Etiketlerini Yükle
cache_t2b = torch.load(TASK2B_CACHE, map_location="cpu", weights_only=False)
X_t2b = torch.cat([cache_t2b["X_train"], cache_t2b["X_test"]], dim=0).numpy()
Y_t2b = np.vstack([cache_t2b["train_labels"], cache_t2b["test_labels"]])
t2_classes = list(cache_t2b["target_classes"])

t2_dominant_labels = []
for row in Y_t2b:
    if row.sum() == 0:
        t2_dominant_labels.append("Unlabeled ()")
    else:
        first_idx = int(np.argmax(row))
        t2_dominant_labels.append(t2_classes[first_idx])

# 3. t-SNE ile 2 Boyuta İndirgeme
print("t-SNE boyut indirgeme hesaplanıyor...")
tsne_t1 = TSNE(n_components=2, perplexity=25, random_state=42, init="pca", learning_rate="auto")
coords_t1 = tsne_t1.fit_transform(X_t1)

tsne_t2b = TSNE(n_components=2, perplexity=6, random_state=42, init="pca", learning_rate="auto")
coords_t2b = tsne_t2b.fit_transform(X_t2b)

# 4. Akademik Makale Kalitesinde Yan Yana 2 Panelli Scatter Plot Çizimi
plt.rcParams["font.family"] = "sans-serif"
fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), dpi=300)

# Renk paleti
palette = {
    "Political": "#1f77b4",
    "Economic": "#ff7f0e",
    "Health_and_safety": "#2ca02c",
    "Legality_Constitutionality_and_jurisprudence": "#d62728",
    "Policy_prescription_and_evaluation": "#9467bd",
    "Crime_and_punishment": "#8c564b",
    "Security_and_defense": "#e377c2",
    "Public_opinion": "#17becf",
    "Cultural_identity": "#bcbd22",
    "Other Frames": "#7f7f7f",
    "Unlabeled ()": "#cccccc",
}

# Kısa ve okunaklı lejant isimleri
kisa_isim = {
    "Legality_Constitutionality_and_jurisprudence": "Legality & Jurisprudence",
    "Policy_prescription_and_evaluation": "Policy Prescription",
    "Health_and_safety": "Health & Safety",
    "Crime_and_punishment": "Crime & Punishment",
    "Security_and_defense": "Security & Defense",
    "Public_opinion": "Public Opinion",
    "Cultural_identity": "Cultural Identity",
}

# --- SOL PANEL: TASK 1 (XLM-RoBERTa Multilingual) ---
ax1 = axes[0]
benzersiz_t1 = sorted(list(set(t1_dominant_labels)))
for lbl in benzersiz_t1:
    mask = np.array(t1_dominant_labels) == lbl
    renk = palette.get(lbl, "#555555")
    etiket_adi = kisa_isim.get(lbl, lbl)
    ax1.scatter(
        coords_t1[mask, 0],
        coords_t1[mask, 1],
        c=renk,
        label=f"{etiket_adi} (n={mask.sum()})",
        s=55,
        alpha=0.85,
        edgecolors="white",
        linewidth=0.6,
    )

ax1.set_title("(a) Task 1: Multilingual Text Space (XLM-RoBERTa, N=249)", fontsize=12, fontweight="bold", pad=12)
ax1.set_xlabel("t-SNE Dimension 1", fontsize=10)
ax1.set_ylabel("t-SNE Dimension 2", fontsize=10)
ax1.grid(True, linestyle="--", alpha=0.25)
ax1.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.9)

# --- SAĞ PANEL: TASK 2b (Multimodal Fusion Space) ---
ax2 = axes[1]
benzersiz_t2 = sorted(list(set(t2_dominant_labels)))
for lbl in benzersiz_t2:
    mask = np.array(t2_dominant_labels) == lbl
    renk = palette.get(lbl, "#333333")
    etiket_adi = kisa_isim.get(lbl, lbl)
    ax2.scatter(
        coords_t2b[mask, 0],
        coords_t2b[mask, 1],
        c=renk,
        label=f"{etiket_adi} (n={mask.sum()})",
        s=110,
        alpha=0.9,
        edgecolors="black",
        linewidth=0.8,
    )

ax2.set_title("(b) Task 2b: Multimodal Fusion Space (CLIP + XLM-R + Context, N=20)", fontsize=12, fontweight="bold", pad=12)
ax2.set_xlabel("t-SNE Dimension 1", fontsize=10)
ax2.set_ylabel("t-SNE Dimension 2", fontsize=10)
ax2.grid(True, linestyle="--", alpha=0.25)
ax2.legend(loc="best", fontsize=8.5, frameon=True, framealpha=0.9)

plt.tight_layout()
plt.savefig(CIKTI_GRAFIK, dpi=300, bbox_inches="tight")
print(f"Grafik basariyla olusturuldu ve kaydedildi:\n{CIKTI_GRAFIK}")
plt.show()
