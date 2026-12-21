#PYTHON
#task2b_bigdata_train_fusion_large_local_cpu.py

from pathlib import Path
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import KFold, train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

baslangic_zamani = time.time()
torch.set_num_threads(4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CACHE_DOSYASI = Path("task2b_clip_xlmr_large_ctx_cache.pt")
if not CACHE_DOSYASI.exists():
    raise FileNotFoundError(
        f"{CACHE_DOSYASI} bulunamadı. Drive'dan indirip bu betikle aynı klasöre koy."
    )

cache = torch.load(CACHE_DOSYASI, map_location="cpu", weights_only=False)

X_img: torch.Tensor = cache["image_embeddings"].float()
X_txt: torch.Tensor = cache["text_embeddings"].float()
X_frm: torch.Tensor = cache["text_frame_probs"].float()
has_txt: torch.Tensor = torch.tensor(
    cache["has_text"], dtype=torch.float32
).unsqueeze(-1)
X_all = torch.cat([X_img, X_txt, X_frm, has_txt], dim=-1)

y_all: np.ndarray = np.asarray(cache["labels"], dtype=np.float32)
langs: np.ndarray = np.asarray(cache["langs"])
num_classes = y_all.shape[1]

print(
    f"Cihaz: {device} | Toplam: {len(y_all)} | "
    f"Girdi boyutu: {X_all.shape[1]} | Sınıf: {num_classes}"
)

class TriModalFusionMLP(nn.Module):
    def __init__(self, img_dim=768, txt_dim=1024, frm_dim=14, out_dim=14):
        super().__init__()
        self.img_dim = img_dim
        self.txt_dim = txt_dim
        self.frm_dim = frm_dim
        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(txt_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512 + frm_dim + 1, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.img_dim
        s2 = s1 + self.txt_dim
        h_img = self.img_proj(x[:, :s1])
        h_txt = self.txt_proj(x[:, s1:s2])
        meta = x[:, s2:]
        return self.classifier(torch.cat([h_img, h_txt, meta], dim=-1))

def run_fusion(
    title: str,
    X_tr_np: torch.Tensor,
    y_tr_np: np.ndarray,
    X_te_np: torch.Tensor,
    y_te_np: np.ndarray,
    langs_te: np.ndarray,
) -> None:
    SEEDS = [7, 21, 42]
    EPOCHS = 35
    BATCH_SIZE = 32
    N_SPLITS = 5

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    oof_probs = np.zeros_like(y_tr_np, dtype=np.float32)
    test_probs = np.zeros_like(y_te_np, dtype=np.float32)

    X_tr_dev = X_tr_np.to(device)
    X_te_dev = X_te_np.to(device)

    for fold, (tr_i, va_i) in enumerate(kf.split(np.arange(len(y_tr_np))), start=1):
        dataset = TensorDataset(
            X_tr_dev[tr_i],
            torch.tensor(y_tr_np[tr_i], dtype=torch.float32, device=device),
        )
        fold_va = np.zeros((len(va_i), num_classes), dtype=np.float32)
        fold_te = np.zeros_like(y_te_np, dtype=np.float32)

        for seed in SEEDS:
            torch.manual_seed(seed + fold * 1000)
            model = TriModalFusionMLP(
                X_img.shape[1], X_txt.shape[1], X_frm.shape[1], num_classes
            ).to(device)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=1.5e-3, weight_decay=2e-2
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=EPOCHS
            )
            loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

            model.train()
            for _ in range(EPOCHS):
                for bx, by in loader:
                    optimizer.zero_grad()
                    loss = criterion(model(bx), by)
                    loss.backward()
                    optimizer.step()
                scheduler.step()

            model.eval()
            with torch.no_grad():
                fold_va += torch.sigmoid(model(X_tr_dev[va_i])).cpu().numpy() / len(
                    SEEDS
                )
                fold_te += torch.sigmoid(model(X_te_dev)).cpu().numpy() / len(SEEDS)

        oof_probs[va_i] = fold_va
        test_probs += fold_te / N_SPLITS

    thresholds = np.round(np.arange(0.18, 0.501, 0.02), 2)
    best_th = 0.28
    best_oof = -1.0
    for th in thresholds:
        _, _, oof_f1, _ = precision_recall_fscore_support(
            y_tr_np, (oof_probs >= th).astype(int), average="micro", zero_division=0
        )
        if oof_f1 > best_oof:
            best_oof = float(oof_f1)
            best_th = float(th)

    preds = (test_probs >= best_th).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_te_np, preds, average="micro", zero_division=0
    )
    em = accuracy_score(y_te_np, preds)
    print(f"\n=== {title} ===")
    print(
        f"Train: {len(y_tr_np)} | Test: {len(y_te_np)} | OOF Seçimli Eşik: {best_th:.2f}"
    )
    print(f"Test -> EM: {em:.4f} | P: {p:.4f} | R: {r:.4f} | Micro-F1: {f1:.4f}")
    for lang in ("EN", "BG", "PT", "RU"):
        m = langs_te == lang
        if m.any():
            lp, lr, lf1, _ = precision_recall_fscore_support(
                y_te_np[m], preds[m], average="micro", zero_division=0
            )
            print(
                f"  [{lang}] Örnek: {int(m.sum()):3d} | P: {lp:.4f} | "
                f"R: {lr:.4f} | Micro-F1: {lf1:.4f}"
            )

nonempty_mask = y_all.sum(axis=1) > 0
X_pos, y_pos, langs_pos = X_all[nonempty_mask], y_all[nonempty_mask], langs[nonempty_mask]
tr_a, te_a = train_test_split(np.arange(len(y_pos)), test_size=0.2, random_state=42)
run_fusion(
    "Task 2b (XLM-R-Large+Ctx) — A) Etiketsizler hariç (641 görsel)",
    X_pos[tr_a],
    y_pos[tr_a],
    X_pos[te_a],
    y_pos[te_a],
    langs_pos[te_a],
)

tr_b, te_b = train_test_split(np.arange(len(y_all)), test_size=0.2, random_state=42)
tr_b_pos = tr_b[y_all[tr_b].sum(axis=1) > 0]
run_fusion(
    "Task 2b (XLM-R-Large+Ctx) — B) Train sadece pozitif, Test orijinal (149 görsel)",
    X_all[tr_b_pos],
    y_all[tr_b_pos],
    X_all[te_b],
    y_all[te_b],
    langs[te_b],
)

print(f"\nToplam Süre: {time.time() - baslangic_zamani:.2f} saniye")
