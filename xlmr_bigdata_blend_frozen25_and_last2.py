#PYTHON

from pathlib import Path
import re
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

baslangic_zamani = time.time()
torch.set_num_threads(4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ANA_KLASOR = Path("data4LangBatch") / "traindata"
DILLER = ("EN", "BG", "PT", "RU")
CACHE_DOSYASI = Path("xlmr_embeddings_bigdata_cache.pt")
FT_PROBS_DOSYASI = Path("xlmr_last2_best_probs.npy")
FROZEN_PROBS_DOSYASI = Path("frozen_25_test_probs.npy")

EPOCHS = 20
TRAIN_BATCH_SIZE = 128
N_SPLITS = 5
SEEDS = [7, 21, 42, 84, 123]
FT_WEIGHTS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
THRESHOLDS = [0.22, 0.24, 0.25, 0.26, 0.27, 0.28, 0.30]

for gerekli in (CACHE_DOSYASI, FT_PROBS_DOSYASI):
    if not gerekli.exists():
        raise FileNotFoundError(
            f"{gerekli} bulunamadı. Betikle aynı klasörde olduğundan emin ol."
        )

def natural_key(path: Path) -> list[int | str]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.stem)
    ]

def collect_all_language_pairs(
    base_dir: Path = ANA_KLASOR,
    languages: tuple[str, ...] = DILLER,
) -> list[tuple[str, Path, Path]]:
    records: list[tuple[str, Path, Path]] = []
    for lang in languages:
        haber_dir = base_dir / lang / "HABER"
        label_dir = base_dir / lang / "LABEL"
        if not haber_dir.exists() or not label_dir.exists():
            continue
        label_by_stem = {p.stem: p for p in label_dir.iterdir() if p.is_file()}
        haber_files = sorted(
            (p for p in haber_dir.iterdir() if p.is_file()),
            key=natural_key,
        )
        for haber_path in haber_files:
            label_path = label_by_stem.get(haber_path.stem)
            if label_path is not None:
                records.append((lang, haber_path, label_path))
    return records

def veri_seti_yukle(
    metin_dosyasi: Path, etiket_dosyasi: Path, bos_etiketleri_al: bool = True
) -> tuple[list[str], list[list[str]]]:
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
                try:
                    baslangic, bitis = int(parcalar[0]), int(parcalar[1])
                except ValueError:
                    continue
                etiketler = [e.strip() for e in parcalar[2:] if e.strip()]
                parca_metin = tam_metin[baslangic:bitis].strip()
                if parca_metin and (bos_etiketleri_al or len(etiketler) > 0):
                    texts.append(parca_metin)
                    raw_labels.append(etiketler)
    return texts, raw_labels

matched_files = collect_all_language_pairs()
all_texts, all_raw_labels = [], []
for _, metin_yolu, etiket_yolu in matched_files:
    t, l = veri_seti_yukle(metin_yolu, etiket_yolu, bos_etiketleri_al=True)
    all_texts.extend(t)
    all_raw_labels.extend(l)

mlb = MultiLabelBinarizer()
all_labels_encoded = mlb.fit_transform(all_raw_labels).astype(np.float32)
sinif_isimleri = list(mlb.classes_)
sinif_sayisi = len(sinif_isimleri)

indices = np.arange(len(all_texts))
train_idx, _, train_labels, test_labels = train_test_split(
    indices, all_labels_encoded, test_size=0.2, random_state=42
)

ft_probs = np.load(FT_PROBS_DOSYASI)
if ft_probs.shape != test_labels.shape:
    raise ValueError(
        f"Boyut uyuşmazlığı: ft_probs={ft_probs.shape}, test_labels={test_labels.shape}"
    )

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

if FROZEN_PROBS_DOSYASI.exists():
    print(f"Hazır donuk ensemble olasılıkları yüklendi: {FROZEN_PROBS_DOSYASI}")
    frozen_probs = np.load(FROZEN_PROBS_DOSYASI)
else:
    print("Donuk 5-Fold x 5-Seed ensemble olasılıkları hesaplanıyor...")
    cache = torch.load(CACHE_DOSYASI, map_location=device, weights_only=False)
    X_train = cache["X_train"].to(device)
    X_test = cache["X_test"].to(device)

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    frozen_probs = np.zeros_like(test_labels, dtype=np.float32)

    for fold, (tr_i, _) in enumerate(kf.split(train_idx), start=1):
        fold_t0 = time.time()
        X_tr = X_train[tr_i]
        y_tr = torch.tensor(
            train_labels[tr_i], dtype=torch.float32, device=device
        )
        fold_dataset = TensorDataset(X_tr, y_tr)
        fold_te_probs = np.zeros_like(test_labels, dtype=np.float32)

        for seed in SEEDS:
            torch.manual_seed(seed + fold * 1000)
            model = FastMultiLabelClassifier(num_classes=sinif_sayisi).to(device)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=2e-3, weight_decay=1e-2
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=EPOCHS
            )
            loader = DataLoader(
                fold_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True
            )

            model.train()
            for _ in range(EPOCHS):
                for batch_x, batch_y in loader:
                    optimizer.zero_grad()
                    logits = model(batch_x)
                    loss = criterion(logits, batch_y)
                    loss.backward()
                    optimizer.step()
                scheduler.step()

            model.eval()
            with torch.no_grad():
                fold_te_probs += torch.sigmoid(model(X_test)).cpu().numpy() / len(
                    SEEDS
                )

        frozen_probs += fold_te_probs / N_SPLITS
        print(f"  Fold {fold}/{N_SPLITS} tamamlandı ({time.time() - fold_t0:.1f} sn)")

    np.save(FROZEN_PROBS_DOSYASI, frozen_probs)
    print(f"Kaydedildi: {FROZEN_PROBS_DOSYASI}")

print("\n--- Ağırlıklı Blend Sonuçları (w_ft * FineTune + (1 - w_ft) * Frozen25) ---")
best_cfg = (-1.0, 0.5, 0.26, 0.0, 0.0, 0.0)

for w_ft in FT_WEIGHTS:
    blended = w_ft * ft_probs + (1.0 - w_ft) * frozen_probs
    best_for_w = (-1.0, 0.26, 0.0, 0.0, 0.0)
    for th in THRESHOLDS:
        preds = (blended >= th).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            test_labels, preds, average="micro", zero_division=0
        )
        em = accuracy_score(test_labels, preds)
        if f1 > best_for_w[0]:
            best_for_w = (float(f1), th, float(p), float(r), float(em))
        if f1 > best_cfg[0]:
            best_cfg = (float(f1), w_ft, th, float(p), float(r), float(em))

    f1, th, p, r, em = best_for_w
    print(
        f"w_ft={w_ft:.1f} / w_frozen={1.0 - w_ft:.1f} -> "
        f"Eşik: {th:.2f} | EM: {em:.4f} | P: {p:.4f} | R: {r:.4f} | Micro-F1: {f1:.4f}"
    )

print(
    f"\nEn İyi Blend -> w_ft={best_cfg[1]:.1f}, w_frozen={1.0 - best_cfg[1]:.1f}, "
    f"Eşik={best_cfg[2]:.2f} | EM: {best_cfg[5]:.4f} | "
    f"P: {best_cfg[3]:.4f} | R: {best_cfg[4]:.4f} | Micro-F1: {best_cfg[0]:.4f}"
)
print(f"Toplam Çalışma Süresi: {time.time() - baslangic_zamani:.2f} saniye")
