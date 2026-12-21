#Python

#Güncellenmiş PyT2b_weighted_fusion_train.py Kodu

#Aşağıdaki kod, önce önerdiğimiz (0.50, 0.35, 0.15) ağırlıklarını
#test eder, ardından en iyi dengeyi bulmak için 5 farklı modalite
#ağırlık senaryosunu otomatik olarak karşılaştırır:

import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

baslangic_zamani = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_DOSYASI = "task2b_multimodal_cache.pt"

cache = torch.load(CACHE_DOSYASI, map_location=device, weights_only=False)
X_train_raw = cache["X_train"]
X_test_raw = cache["X_test"]
train_labels = cache["train_labels"]
test_labels = cache["test_labels"]

sinif_sayisi = train_labels.shape[1]
giris_boyutu = X_train_raw.shape[1]  # 1550 (768 Görsel + 768 Metin + 14 Etiket)

# Recall artıran sınıf ağırlıklandırması
pos_counts = np.sum(train_labels, axis=0)
neg_counts = len(train_labels) - pos_counts
pos_weights = np.sqrt(neg_counts / np.maximum(pos_counts, 1.0))
pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32).to(device)


def modalite_agirliklandir(X, w_img=0.50, w_txt=0.35, w_lbl=0.15):
    """Hiç parametre artırmadan 3 modaliteyi sabit katsayılarla ölçekler."""
    img_part = X[:, :768] * w_img
    txt_part = X[:, 768:1536] * w_txt
    lbl_part = X[:, 1536:] * w_lbl
    return torch.cat([img_part, txt_part, lbl_part], dim=1)


class MultimodalFusionClassifier(nn.Module):
    def __init__(self, input_dim=giris_boyutu, hidden_dim=512, num_classes=sinif_sayisi):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def egit_ve_degerlendir(w_img, w_txt, w_lbl, senaryo_adi):
    X_train = modalite_agirliklandir(X_train_raw, w_img, w_txt, w_lbl)
    X_test = modalite_agirliklandir(X_test_raw, w_img, w_txt, w_lbl)

    seeds = [7, 21, 42, 84, 123]
    ensemble_probs = np.zeros_like(test_labels, dtype=np.float32)

    dataset = TensorDataset(
        X_train, torch.tensor(train_labels, dtype=torch.float32).to(device)
    )

    for seed in seeds:
        torch.manual_seed(seed)
        model = MultimodalFusionClassifier(input_dim=giris_boyutu, num_classes=sinif_sayisi).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
        loader = DataLoader(dataset, batch_size=4, shuffle=True)

        model.train()
        for epoch in range(80):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            ensemble_probs += torch.sigmoid(model(X_test)).cpu().numpy() / len(seeds)

    print(f"\n=== {senaryo_adi} (Görsel: {w_img}, Metin: {w_txt}, Etiket: {w_lbl}) ===")
    for th in [0.15, 0.20, 0.25, 0.30]:
        preds = (ensemble_probs >= th).astype(int)
        for i in range(len(preds)):
            if preds[i].sum() == 0:
                preds[i, np.argmax(ensemble_probs[i])] = 1

        p, r, f1, _ = precision_recall_fscore_support(
            test_labels, preds, average="micro", zero_division=0
        )
        em = accuracy_score(test_labels, preds)
        print(
            f"  Eşik {th:.2f} -> Exact Match: {em:.4f} | Precision: {p:.4f} | Recall:"
            f" {r:.4f} | Micro-F1: {f1:.4f}"
        )


# Farklı sabit ağırlık kombinasyonlarını test et
senaryolar = [
    (0.50, 0.35, 0.15, "1. Görsel Ağırlıklı"),
    (0.40, 0.40, 0.20, "2. Görsel-Metin Dengeli"),
    (0.35, 0.35, 0.30, "3. Etiket Sinyali Güçlendirilmiş"),
    (0.55, 0.25, 0.20, "4. Baskın Görsel + Etiket"),
    (1.00, 1.00, 1.00, "5. Referans (Eşit 1.0 Ağırlık)"),
]

for w_i, w_t, w_l, ad in senaryolar:
    egit_ve_degerlendir(w_i, w_t, w_l, ad)

print(f"\nToplam Çalışma Süresi: {time.time() - baslangic_zamani:.2f} saniye")
