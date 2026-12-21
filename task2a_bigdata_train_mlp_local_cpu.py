#PYTHON
#task2a_bigdata_train_mlp_local_cpu.py

from pathlib import Path
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset
import torch
import torch.nn as nn

baslangic_zamani = time.time()
torch.set_num_threads(4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CACHE_DOSYASI = Path("task2a_clip_large_bigdata_cache.pt")
TEST_PROBS_DOSYASI = Path("task2a_clip_25_test_probs.npy")

if not CACHE_DOSYASI.exists():
    raise FileNotFoundError(
        f"{CACHE_DOSYASI} bulunamadı. Drive'dan indirip bu betikle aynı klasöre koy."
    )

cache = torch.load(CACHE_DOSYASI, map_location="cpu", weights_only=False)
X_all: torch.Tensor = cache["image_embeddings"].float()
y_all: np.ndarray = np.asarray(cache["labels"], dtype=np.float32)
classes: list[str] = list(cache["classes"])
langs: np.ndarray = np.asarray(cache["langs"])
num_classes = len(classes)

indices = np.arange(len(y_all))
train_idx, test_idx, y_train, y_test = train_test_split(
    indices, y_all, test_size=0.2, random_state=42
)
X_train = X_all[train_idx].to(device)
X_test = X_all[test_idx].to(device)
langs_test = langs[test_idx]

print(
    f"Cihaz: {device} | Toplam: {len(y_all)} | Train: {len(train_idx)} | "
    f"Test: {len(test_idx)} | Sınıf: {num_classes}"
)

class ImageFrameMLP(nn.Module):
    def __init__(self, input_dim: int = 768, hidden_dim: int = 256, out_dim: int = 14):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

SEEDS = [7, 21, 42, 84, 123]
EPOCHS = 35
BATCH_SIZE = 32
N_SPLITS = 5

kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
oof_probs = np.zeros_like(y_train, dtype=np.float32)
test_probs = np.zeros_like(y_test, dtype=np.float32)

for fold, (tr_i, va_i) in enumerate(kf.split(train_idx), start=1):
    X_tr = X_train[tr_i]
    y_tr = torch.tensor(y_train[tr_i], dtype=torch.float32, device=device)
    X_va = X_train[va_i]

    fold_va_probs = np.zeros((len(va_i), num_classes), dtype=np.float32)
    fold_te_probs = np.zeros_like(y_test, dtype=np.float32)
    dataset = TensorDataset(X_tr, y_tr)

    for seed in SEEDS:
        torch.manual_seed(seed + fold * 1000)
        model = ImageFrameMLP(
            input_dim=X_all.shape[1], hidden_dim=256, out_dim=num_classes
        ).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=2e-3, weight_decay=2e-2
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS
        )
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

        model.train()
        for _ in range(EPOCHS):
            for bx, by in loader:
                optimizer.zero_grad()
                logits = model(bx)
                loss = criterion(logits, by)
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

np.save(TEST_PROBS_DOSYASI, test_probs)

thresholds = np.round(np.arange(0.16, 0.421, 0.02), 2)
best_th = 0.26
best_oof_f1 = -1.0

print("\n--- Task 2a (CLIP-Large Image-Only, 5-Fold x 5-Seed) Eşik Taraması ---")
for th in thresholds:
    oof_pred = (oof_probs >= th).astype(int)
    _, _, oof_f1, _ = precision_recall_fscore_support(
        y_train, oof_pred, average="micro", zero_division=0
    )
    if oof_f1 > best_oof_f1:
        best_oof_f1 = float(oof_f1)
        best_th = float(th)

    te_pred = (test_probs >= th).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_test, te_pred, average="micro", zero_division=0
    )
    em = accuracy_score(y_test, te_pred)
    print(
        f"Eşik {th:.2f} | OOF F1: {oof_f1:.4f} || Test -> "
        f"EM: {em:.4f} | P: {p:.4f} | R: {r:.4f} | Micro-F1: {f1:.4f}"
    )

final_preds = (test_probs >= best_th).astype(int)
fp, fr, ff1, _ = precision_recall_fscore_support(
    y_test, final_preds, average="micro", zero_division=0
)
fem = accuracy_score(y_test, final_preds)

print(
    f"\nOOF Seçimli En İyi Eşik ({best_th:.2f}) -> "
    f"EM: {fem:.4f} | P: {fp:.4f} | R: {fr:.4f} | Micro-F1: {ff1:.4f}"
)

print("\n--- Dil Bazlı Test Kırılımı ---")
for lang in ("EN", "BG", "PT", "RU"):
    mask = langs_test == lang
    if not mask.any():
        continue
    lp, lr, lf1, _ = precision_recall_fscore_support(
        y_test[mask], final_preds[mask], average="micro", zero_division=0
    )
    print(
        f"  [{lang}] Örnek: {int(mask.sum()):3d} | P: {lp:.4f} | "
        f"R: {lr:.4f} | Micro-F1: {lf1:.4f}"
    )

print(
    f"\nKaydedildi: {TEST_PROBS_DOSYASI} | "
    f"Toplam Süre: {time.time() - baslangic_zamani:.2f} saniye"
)
