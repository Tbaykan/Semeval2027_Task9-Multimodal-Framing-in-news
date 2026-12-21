#Python

#task2a_ensemble_train
#PyT2a_image_only_CLIP_Large_ensemble_train_HighRecall

#2. Adım: 5-Model Multi-Seed Ensemble Eğitimi
#Önbellek oluştuktan sonra, tıpkı metin projenizdeki gibi saniyeler içinde 5 farklı seed ile
#eğitim yapıp F1 skorlarını ölçen kod:

import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


#Aşağıdaki iki satır değiştirildi. (PyT2a_image_only_CLIP_Base_ensemble_train_HighRecall.py)
#daki ile tek farkı budur.
#CACHE_DOSYASI = "task2a_clip_large_cache.pt"
#hidden_dim=384

baslangic_zamani = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_DOSYASI = "task2a_clip_large_cache.pt"

cache = torch.load(CACHE_DOSYASI, map_location=device, weights_only=False)
X_train = cache["X_train"]
X_test = cache["X_test"]
train_labels = cache["train_labels"]
test_labels = cache["test_labels"]

sinif_sayisi = train_labels.shape[1]
giris_boyutu = X_train.shape[1]

# 1. Sınıf Dengesizliği İçin Otomatik pos_weight Hesabı (Recall Artırıcı)
pos_counts = np.sum(train_labels, axis=0)
neg_counts = len(train_labels) - pos_counts
# Sıfıra bölmeyi önlemek ve aşırı uçları dengelemek için clamp/sqrt kullanıyoruz
pos_weights = np.sqrt(neg_counts / np.maximum(pos_counts, 1.0))
pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32).to(device)


class FastMultiLabelClassifier(nn.Module):

    def __init__(
        self, input_dim=giris_boyutu, hidden_dim=384, num_classes=sinif_sayisi
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.30),  # Küçük veride biraz daha esnek öğrenme
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


seeds = [7, 21, 42, 84, 123]
ensemble_probs = np.zeros_like(test_labels, dtype=np.float32)

dataset = TensorDataset(
    X_train, torch.tensor(train_labels, dtype=torch.float32).to(device)
)

for seed in seeds:
    torch.manual_seed(seed)
    model = FastMultiLabelClassifier(
        input_dim=giris_boyutu, num_classes=sinif_sayisi
    ).to(device)
    # pos_weight eklendi
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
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
        ensemble_probs += torch.sigmoid(model(X_test)).cpu().numpy() / len(
            seeds
        )

print("\n--- Task 2a (Recall Optimizasyonlu) Sonuçlar ---")
for th in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
    preds = (ensemble_probs >= th).astype(int)

    # Eğer bir görsel için hiçbir sınıf eşiği geçemediyse en yüksek olasılıklıyı seç
    for i in range(len(preds)):
        if preds[i].sum() == 0:
            preds[i, np.argmax(ensemble_probs[i])] = 1

    p, r, f1, _ = precision_recall_fscore_support(
        test_labels, preds, average="micro", zero_division=0
    )
    em = accuracy_score(test_labels, preds)
    print(
        f"Eşik {th:.2f} -> Exact Match: {em:.4f} | Precision: {p:.4f} | Recall:"
        f" {r:.4f} | Micro-F1: {f1:.4f}"
    )

print(f"\nToplam Çalışma Süresi: {time.time() - baslangic_zamani:.2f} saniye")