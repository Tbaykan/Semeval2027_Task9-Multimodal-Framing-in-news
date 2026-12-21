# PYTHON
# task2_bigdata_blend_2b_and_2a_cpu.py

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

DRIVE_DIR = Path("/content/drive/MyDrive/semeval2027")
CACHE_DOSYASI = (
    DRIVE_DIR / "task2b_clip_xlmr_large_ctx_cache.pt"
    if (DRIVE_DIR / "task2b_clip_xlmr_large_ctx_cache.pt").exists()
    else Path("task2b_clip_xlmr_large_ctx_cache.pt")
)
if not CACHE_DOSYASI.exists():
    raise FileNotFoundError(
        f"{CACHE_DOSYASI} bulunamadı. Dosyayı betikle aynı klasöre veya Drive semeval2027 dizinine koy."
    )

cache = torch.load(CACHE_DOSYASI, map_location="cpu", weights_only=False)
X_img: torch.Tensor = cache["image_embeddings"].float()
X_txt: torch.Tensor = cache["text_embeddings"].float()
X_frm: torch.Tensor = cache["text_frame_probs"].float()
has_txt: torch.Tensor = torch.tensor(
    cache["has_text"], dtype=torch.float32
).unsqueeze(-1)
X_2b = torch.cat([X_img, X_txt, X_frm, has_txt], dim=-1)

y_all: np.ndarray = np.asarray(cache["labels"], dtype=np.float32)
langs: np.ndarray = np.asarray(cache["langs"])
num_classes = y_all.shape[1]


class ImageFrameMLP(nn.Module):
    def __init__(self, img_dim=768, hidden_dim=256, out_dim=14):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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


def train_oof_and_test(
        model_builder,
        X_tr: torch.Tensor,
        y_tr: np.ndarray,
        X_te: torch.Tensor,
        lr: float,
) -> tuple[np.ndarray, np.ndarray]:
    SEEDS = [7, 21, 42]
    EPOCHS = 35
    BATCH_SIZE = 32
    N_SPLITS = 5

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    oof = np.zeros_like(y_tr, dtype=np.float32)
    test = np.zeros((len(X_te), num_classes), dtype=np.float32)

    X_tr_dev = X_tr.to(device)
    X_te_dev = X_te.to(device)

    for fold, (tr_i, va_i) in enumerate(kf.split(np.arange(len(y_tr))), start=1):
        dataset = TensorDataset(
            X_tr_dev[tr_i],
            torch.tensor(y_tr[tr_i], dtype=torch.float32, device=device),
        )
        fold_va = np.zeros((len(va_i), num_classes), dtype=np.float32)
        fold_te = np.zeros((len(X_te), num_classes), dtype=np.float32)

        for seed in SEEDS:
            torch.manual_seed(seed + fold * 1000)
            model = model_builder().to(device)
            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, weight_decay=2e-2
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
                fold_te += torch.sigmoid(model(X_te_dev)).cpu().numpy() / len(
                    SEEDS
                )

        oof[va_i] = fold_va
        test += fold_te / N_SPLITS
    return oof, test


def evaluate_blend_scenario(
        title: str,
        tr_idx: np.ndarray,
        te_idx: np.ndarray,
) -> None:
    y_tr = y_all[tr_idx]
    y_te = y_all[te_idx]
    langs_te = langs[te_idx]

    oof_2b, te_2b = train_oof_and_test(
        lambda: TriModalFusionMLP(
            X_img.shape[1], X_txt.shape[1], X_frm.shape[1], num_classes
        ),
        X_2b[tr_idx],
        y_tr,
        X_2b[te_idx],
        lr=1.5e-3,
    )
    oof_2a, te_2a = train_oof_and_test(
        lambda: ImageFrameMLP(X_img.shape[1], 256, num_classes),
        X_img[tr_idx],
        y_tr,
        X_img[te_idx],
        lr=2e-3,
    )

    weights_2b = [0.0, 0.35, 0.50, 0.65, 0.75, 1.0]
    thresholds = np.round(np.arange(0.18, 0.421, 0.02), 2)

    print(f"\n=== {title} (Train: {len(tr_idx)} | Test: {len(te_idx)}) ===")
    best_oof_overall = (-1.0, 0.65, 0.26)
    for w_2b in weights_2b:
        oof_b = w_2b * oof_2b + (1.0 - w_2b) * oof_2a
        te_b = w_2b * te_2b + (1.0 - w_2b) * te_2a

        best_th = 0.26
        best_oof_f1 = -1.0
        for th in thresholds:
            _, _, oof_f1, _ = precision_recall_fscore_support(
                y_tr, (oof_b >= th).astype(int), average="micro", zero_division=0
            )
            if oof_f1 > best_oof_f1:
                best_oof_f1 = float(oof_f1)
                best_th = float(th)

        if best_oof_f1 > best_oof_overall[0]:
            best_oof_overall = (best_oof_f1, w_2b, best_th)

        preds = (te_b >= best_th).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_te, preds, average="micro", zero_division=0
        )
        em = accuracy_score(y_te, preds)
        print(
            f"  w_2b={w_2b:.2f} / w_2a={1.0 - w_2b:.2f} | "
            f"OOF Eşik: {best_th:.2f} (OOF F1: {best_oof_f1:.4f}) || "
            f"Test -> EM: {em:.4f} | P: {p:.4f} | R: {r:.4f} | Micro-F1: {f1:.4f}"
        )

    _, bw, bth = best_oof_overall
    final_preds = ((bw * te_2b + (1.0 - bw) * te_2a) >= bth).astype(int)
    print(f"  -> OOF Seçimli En İyi Blend: w_2b={bw:.2f}, Eşik={bth:.2f}")
    for lang in ("EN", "BG", "PT", "RU"):
        m = langs_te == lang
        if m.any():
            lp, lr, lf1, _ = precision_recall_fscore_support(
                y_te[m], final_preds[m], average="micro", zero_division=0
            )
            print(
                f"     [{lang}] Örnek: {int(m.sum()):3d} | P: {lp:.4f} | "
                f"R: {lr:.4f} | Micro-F1: {lf1:.4f}"
            )


# Senaryo A: Etiketsizler tamamen hariç (641 görsel)
pos_idx = np.where(y_all.sum(axis=1) > 0)[0]
tr_a_rel, te_a_rel = train_test_split(
    np.arange(len(pos_idx)), test_size=0.2, random_state=42
)
evaluate_blend_scenario(
    "Senaryo A — Etiketsizler hariç (641 görsel)",
    pos_idx[tr_a_rel],
    pos_idx[te_a_rel],
)

# Senaryo B: Train sadece pozitif, Test orijinal (149 görsel, boşlar dahil)
tr_b, te_b = train_test_split(
    np.arange(len(y_all)), test_size=0.2, random_state=42
)
tr_b_pos = tr_b[y_all[tr_b].sum(axis=1) > 0]
evaluate_blend_scenario(
    "Senaryo B — Train sadece pozitif, Test orijinal (149 görsel)",
    tr_b_pos,
    te_b,
)

print(f"\nToplam Süre: {time.time() - baslangic_zamani:.2f} saniye")
