#python

#Etiket Bazlı Performans Tablosunu veren kod.

import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

baslangic_zamani = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_DOSYASI = "xlmr_embeddings_cache.pt"


def veri_seti_yukle(metin_dosyasi, etiket_dosyasi, bos_etiketleri_al=True):
    with open(metin_dosyasi, "r", encoding="utf-8", newline="") as f:
        tam_metin = f.read()

    texts, raw_labels = [], []
    with open(etiket_dosyasi, "r", encoding="utf-8", newline="") as f:
        for satir in f:
            temiz_satir = satir.rstrip("\r\n")
            if not temiz_satir:
                continue
            parcalar = temiz_satir.split("\t")
            if len(parcalar) >= 2:
                baslangic, bitis = int(parcalar[0]), int(parcalar[1])
                etiketler = [e.strip() for e in parcalar[2:] if e.strip()]
                parca_metin = tam_metin[baslangic:bitis].strip()
                if parca_metin and (bos_etiketleri_al or len(etiketler) > 0):
                    texts.append(parca_metin)
                    raw_labels.append(etiketler)
    return texts, raw_labels


ana_klasor = "trialdata"
diller = ["EN", "BG", "PT", "RU"]
makale_numaralari = [1, 2, 3, 4, 5]

all_texts, all_raw_labels = [], []
for dil in diller:
    veri_klasoru = os.path.join(ana_klasor, dil)
    for no in makale_numaralari:
        metin_yolu = os.path.join(veri_klasoru, f"{dil}_TRAIL_{no}1.txt")
        etiket_yolu = os.path.join(veri_klasoru, f"{dil}_TRAIL_{no}0.txt")
        if os.path.exists(metin_yolu) and os.path.exists(etiket_yolu):
            t, l = veri_seti_yukle(metin_yolu, etiket_yolu, bos_etiketleri_al=True)
            all_texts.extend(t)
            all_raw_labels.extend(l)

mlb = MultiLabelBinarizer()
all_labels_encoded = mlb.fit_transform(all_raw_labels)
sinif_sayisi = len(mlb.classes_)

_, test_texts, train_labels, test_labels = train_test_split(
    all_texts, all_labels_encoded, test_size=0.2, random_state=42
)

cache = torch.load(CACHE_DOSYASI, map_location=device)
X_train = cache["X_train"]
X_test = cache["X_test"]


class FastMultiLabelClassifier(nn.Module):

    def __init__(self, input_dim=768, hidden_dim=256, num_classes=sinif_sayisi):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def model_egit_ve_tahmin_et(X_tr, y_tr, X_val, seed):
    torch.manual_seed(seed)
    model = FastMultiLabelClassifier(num_classes=sinif_sayisi).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    ds = TensorDataset(X_tr, torch.tensor(y_tr, dtype=torch.float32).to(device))
    loader = DataLoader(ds, batch_size=8, shuffle=True)

    model.train()
    for epoch in range(60):
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X_val)).cpu().numpy()


# 1. ADIM: Test seti için mevcut 5-Seed Ensemble tahminleri
seeds = [7, 21, 42, 84, 123]
ensemble_probs = np.zeros_like(test_labels, dtype=np.float32)
for seed in seeds:
    ensemble_probs += model_egit_ve_tahmin_et(
        X_train, train_labels, X_test, seed
    ) / len(seeds)

print("--- 1. GENEL EŞİK TARAMASI (0.40 - 0.65) ---")
for th in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
    preds = (ensemble_probs >= th).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        test_labels, preds, average="micro", zero_division=0
    )
    em = accuracy_score(test_labels, preds)
    print(
        f"Eşik {th:.2f} -> Exact Match: {em:.4f} | Precision: {p:.4f} | Recall:"
        f" {r:.4f} | F1: {f1:.4f}"
    )

# 2. ADIM: Data Leakage olmadan Out-of-Fold (OOF) ile Etiket Bazlı Eşik Bulma
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = np.zeros_like(train_labels, dtype=np.float32)

for train_idx, val_idx in kf.split(X_train):
    X_tr_fold, y_tr_fold = X_train[train_idx], train_labels[train_idx]
    X_val_fold = X_train[val_idx]
    for seed in [7, 21, 42]:
        oof_probs[val_idx] += model_egit_ve_tahmin_et(
            X_tr_fold, y_tr_fold, X_val_fold, seed
        ) / 3.0

# Her etiket (sınıf) için en yüksek F1 veren eşiği OOF üzerinden bul
aday_esikler = np.arange(0.30, 0.66, 0.05)
en_iyi_esikler = np.full(sinif_sayisi, 0.45)

for c in range(sinif_sayisi):
    if train_labels[:, c].sum() < 3:  # Çok nadir sınıflarda varsayılan 0.45 kalsın
        continue
    en_iyi_f1 = -1.0
    for th in aday_esikler:
        skor = f1_score(
            train_labels[:, c],
            (oof_probs[:, c] >= th).astype(int),
            zero_division=0,
        )
        if skor > en_iyi_f1:
            en_iyi_f1 = skor
            en_iyi_esikler[c] = th

# Bulunan sınıf bazlı eşikleri test setine uygula
tuned_preds = (ensemble_probs >= en_iyi_esikler).astype(int)
p, r, f1, _ = precision_recall_fscore_support(
    test_labels, tuned_preds, average="micro", zero_division=0
)
em = accuracy_score(test_labels, tuned_preds)

print("\n--- 2. ETİKET BAZLI OPTİMİZE EDİLMİŞ EŞİK (PER-CLASS TUNING) ---")
print(
    f"Per-Class Tuned -> Exact Match: {em:.4f} | Precision: {p:.4f} | Recall:"
    f" {r:.4f} | F1: {f1:.4f}"
)

# 3. ADIM: Etiket Bazlı Hata Analizi (Per-Class Error Analysis)
print("\n" + "=" * 75)
print("3. ETİKET BAZLI HATA ANALİZİ (PER-CLASS ERROR ANALYSIS)")
print("=" * 75)

rapor_dict = classification_report(
    test_labels,
    tuned_preds,
    target_names=mlb.classes_,
    output_dict=True,
    zero_division=0,
)

mcm = multilabel_confusion_matrix(test_labels, tuned_preds)

analiz_listesi = []
for idx, sinif_adi in enumerate(mlb.classes_):
    tn, fp, fn, tp = mcm[idx].ravel()
    egitim_sayisi = int(train_labels[:, idx].sum())
    test_sayisi = int(test_labels[:, idx].sum())
    secilen_esik = en_iyi_esikler[idx]

    analiz_listesi.append({
        "Etiket (Sınıf)": sinif_adi,
        "Eğitim_Adet": egitim_sayisi,
        "Test_Adet": test_sayisi,
        "Eşik": round(float(secilen_esik), 2),
        "TP (Doğru)": int(tp),
        "FP (Yanlış Alarm)": int(fp),
        "FN (Kaçırılan)": int(fn),
        "Precision": round(rapor_dict[sinif_adi]["precision"], 4),
        "Recall": round(rapor_dict[sinif_adi]["recall"], 4),
        "F1": round(rapor_dict[sinif_adi]["f1-score"], 4),
    })

df_analiz = pd.DataFrame(analiz_listesi)
df_sirali = df_analiz.sort_values(
    by=["F1", "Test_Adet"], ascending=[False, False]
)

print("\n--- TÜM ETİKETLERİN PERFORMANS VE HATA TABLOSU ---")
print(df_sirali.to_string(index=False))

zorlanilan = df_sirali[(df_sirali["Test_Adet"] > 0) & (df_sirali["F1"] < 0.40)]
print("\n--- MODELİN EN ÇOK ZORLANDIĞI ETİKETLER (Test Adedi > 0 ve F1 < 0.40) ---")
if len(zorlanilan) > 0:
    print(
        zorlanilan[[
            "Etiket (Sınıf)",
            "Eğitim_Adet",
            "Test_Adet",
            "TP (Doğru)",
            "FP (Yanlış Alarm)",
            "FN (Kaçırılan)",
            "F1",
        ]].to_string(index=False)
    )
else:
    print("Tüm aktif sınıflarda F1 >= 0.40 üzerinde!")

print("\n--- YANLIŞ TAHMİN EDİLEN ÖRNEKLERDEN KESİTLER (İLK 5 HATA) ---")
hata_sayaci = 0
for i in range(len(test_labels)):
    gercek = set(mlb.classes_[test_labels[i] == 1])
    tahmin = set(mlb.classes_[tuned_preds[i] == 1])
    if gercek != tahmin:
        hata_sayaci += 1
        kisa_metin = test_texts[i].replace("\n", " ")[:110]
        print(f"\n[Test Örneği #{i}] Metin: \"{kisa_metin}...\"")
        print(f"  -> Gerçek Etiketler : {list(gercek) if gercek else ['(Etiketsiz)']}")
        print(f"  -> Model Tahmini    : {list(tahmin) if tahmin else ['(Etiketsiz)']}")
        if hata_sayaci >= 5:
            break

print(f"\nToplam Çalışma Süresi: {time.time() - baslangic_zamani:.2f} saniye")
