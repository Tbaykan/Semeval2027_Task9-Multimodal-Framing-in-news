#PYTHON

from pathlib import Path
import re
import time
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

baslangic_zamani = time.time()
torch.set_num_threads(4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ANA_KLASOR = Path(r"data4LangBatch\traindata")
DILLER = ("EN", "BG", "PT", "RU")
CACHE_DOSYASI = Path("xlmr_embeddings_bigdata_cache.pt")
EPOCHS = 20
TRAIN_BATCH_SIZE = 128
N_SPLITS = 5
SEEDS = [7, 21, 42, 84, 123]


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


if not CACHE_DOSYASI.exists():
    raise FileNotFoundError(
        f"{CACHE_DOSYASI} bulunamadı. Önce önbelleği oluşturan betiği çalıştır."
    )

matched_files = collect_all_language_pairs()
all_texts, all_raw_labels = [], []
for _, metin_yolu, etiket_yolu in matched_files:
    t, l = veri_seti_yukle(metin_yolu, etiket_yolu, bos_etiketleri_al=True)
    all_texts.extend(t)
    all_raw_labels.extend(l)

mlb = MultiLabelBinarizer()
all_labels_encoded = mlb.fit_transform(all_raw_labels)
sinif_isimleri = list(mlb.classes_)
sinif_sayisi = len(sinif_isimleri)

# Önbellekteki 80/20 ayrım ile birebir aynı indeksleri üret
indices = np.arange(len(all_texts))
train_idx, _, train_labels, test_labels = train_test_split(
    indices, all_labels_encoded, test_size=0.2, random_state=42
)

cache = torch.load(CACHE_DOSYASI, map_location=device, weights_only=False)
X_train = cache["X_train"].to(device)
X_test = cache["X_test"].to(device)

print(
    f"Train (5-fold OOF): {len(train_idx)} | Test (dokunulmaz): {len(test_labels)}"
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


kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
oof_probs = np.zeros_like(train_labels, dtype=np.float32)
test_probs = np.zeros_like(test_labels, dtype=np.float32)

for fold, (tr_i, va_i) in enumerate(kf.split(train_idx), start=1):
    fold_t0 = time.time()
    X_tr = X_train[tr_i]
    y_tr = torch.tensor(train_labels[tr_i], dtype=torch.float32, device=device)
    X_va = X_train[va_i]

    fold_va_probs = np.zeros((len(va_i), sinif_sayisi), dtype=np.float32)
    fold_te_probs = np.zeros_like(test_labels, dtype=np.float32)
    fold_dataset = TensorDataset(X_tr, y_tr)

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
            fold_va_probs += torch.sigmoid(model(X_va)).cpu().numpy() / len(
                SEEDS
            )
            fold_te_probs += torch.sigmoid(model(X_test)).cpu().numpy() / len(
                SEEDS
            )

    oof_probs[va_i] = fold_va_probs
    test_probs += fold_te_probs / N_SPLITS
    print(f"Fold {fold}/{N_SPLITS} tamamlandı ({time.time() - fold_t0:.2f} sn)")

# 1) OOF üzerinde genel eşik taraması (0.16 - 0.36)
global_grid = np.round(np.arange(0.16, 0.361, 0.02), 2)
best_global_th = 0.28
best_oof_micro_f1 = -1.0

print("\n--- Genel Eşik Taraması (5-Fold OOF -> Test) ---")
for th in global_grid:
    oof_pred = (oof_probs >= th).astype(int)
    _, _, oof_f1, _ = precision_recall_fscore_support(
        train_labels, oof_pred, average="micro", zero_division=0
    )
    if oof_f1 > best_oof_micro_f1:
        best_oof_micro_f1 = oof_f1
        best_global_th = float(th)

    test_pred = (test_probs >= th).astype(int)
    tp, tr, tf1, _ = precision_recall_fscore_support(
        test_labels, test_pred, average="micro", zero_division=0
    )
    tem = accuracy_score(test_labels, test_pred)
    print(
        f"Eşik {th:.2f} | OOF F1: {oof_f1:.4f} || Test -> EM: {tem:.4f} | "
        f"P: {tp:.4f} | R: {tr:.4f} | Micro-F1: {tf1:.4f}"
    )

# 2) OOF üzerinde sınıf bazlı eşik optimizasyonu (0.16 - 0.50)
per_class_grid = np.round(np.arange(0.16, 0.501, 0.02), 2)
class_thresholds = np.full(sinif_sayisi, best_global_th, dtype=np.float32)

print("\n--- 5-Fold OOF ile Seçilen Sınıf Bazlı Eşikler ---")
for c, sinif in enumerate(sinif_isimleri):
    best_c_th = best_global_th
    best_c_f1 = -1.0
    for th in per_class_grid:
        c_f1 = f1_score(
            train_labels[:, c],
            (oof_probs[:, c] >= th).astype(int),
            zero_division=0,
        )
        if c_f1 > best_c_f1:
            best_c_f1 = c_f1
            best_c_th = float(th)
    class_thresholds[c] = best_c_th
    print(f"  {sinif:46s} -> eşik: {best_c_th:.2f} (OOF F1: {best_c_f1:.4f})")

# 3) Test üzerinde nihai karşılaştırma
final_global_preds = (test_probs >= best_global_th).astype(int)
gp, gr, gf1, _ = precision_recall_fscore_support(
    test_labels, final_global_preds, average="micro", zero_division=0
)
gem = accuracy_score(test_labels, final_global_preds)

final_class_preds = (test_probs >= class_thresholds).astype(int)
cp, cr, cf1, _ = precision_recall_fscore_support(
    test_labels, final_class_preds, average="micro", zero_division=0
)
cem = accuracy_score(test_labels, final_class_preds)

print("\n=== Test Özeti (Ağırlıksız BCE + 5-Fold OOF Seçimi) ===")
print(
    f"En İyi Genel Eşik ({best_global_th:.2f}) -> EM: {gem:.4f} | "
    f"P: {gp:.4f} | R: {gr:.4f} | Micro-F1: {gf1:.4f}"
)
print(
    f"Sınıf Bazlı Eşikler      -> EM: {cem:.4f} | "
    f"P: {cp:.4f} | R: {cr:.4f} | Micro-F1: {cf1:.4f}"
)
print(f"\nToplam Çalışma Süresi: {time.time() - baslangic_zamani:.2f} saniye")
