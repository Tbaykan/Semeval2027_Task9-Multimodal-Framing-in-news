#python

#Alt 10 katmanı dondurulmuş, yalnızca son 2 transformer
#katmanı (encoder.layer.10 ve encoder.layer.11) ile
# sınıflandırma başlığını eğiten gerçek xlm-roberta-base
# kısmi fine-tuning betiğini aşağıdadır. Donuk hatta en
# iyi sonucu veren ağırlıksız BCEWithLogitsLoss() ve
# birebir aynı 80/20 (random_state=42) test bölmesi
# korunuyor; böylece donuk tavan olan 0.5675 (0.26 eşiğinde 0.5693)
# ile doğrudan kıyaslama yapılabilir.


import gc
from pathlib import Path
import re
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

baslangic_zamani = time.time()
torch.set_num_threads(4)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ANA_KLASOR = Path(r"data4LangBatch\traindata")
DILLER = ("EN", "BG", "PT", "RU")
MODEL_ADI = "xlm-roberta-base"
BEST_MODEL_DOSYASI = Path("xlmr_last2_best.pt")

SEED = 42
MAX_LENGTH = 128
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
EVAL_BATCH_SIZE = 16
EPOCHS = 3
ENCODER_LR = 3e-5
HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-2
THRESHOLDS = [0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.35]

torch.manual_seed(SEED)
np.random.seed(SEED)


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

train_texts, test_texts, train_labels, test_labels = train_test_split(
    all_texts, all_labels_encoded, test_size=0.2, random_state=42
)
print(
    f"Cihaz: {device} | Train: {len(train_texts)} | Test: {len(test_texts)} | Sınıf: {sinif_sayisi}"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ADI)


class SpanFramingDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, np.ndarray]:
        return self.texts[idx], self.labels[idx]


def collate_dynamic(
    batch: list[tuple[str, np.ndarray]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    batch_texts = [item[0] for item in batch]
    batch_labels = np.stack([item[1] for item in batch], axis=0)
    encoded = tokenizer(
        batch_texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    return encoded, torch.tensor(batch_labels, dtype=torch.float32)


train_loader = DataLoader(
    SpanFramingDataset(train_texts, train_labels),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_dynamic,
)
test_loader = DataLoader(
    SpanFramingDataset(test_texts, test_labels),
    batch_size=EVAL_BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_dynamic,
)


class XLMRPartialFineTuner(nn.Module):
    def __init__(self, model_name: str, num_classes: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)

        for param in self.encoder.parameters():
            param.requires_grad = False

        for layer_idx in (-2, -1):
            for param in self.encoder.encoder.layer[layer_idx].parameters():
                param.requires_grad = True

        hidden_size = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, num_classes),
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # Alt 10 katman ve embeddings için autograd grafiği hiç kurulmaz
        with torch.no_grad():
            hidden = self.encoder.embeddings(input_ids=input_ids)
            extended_mask = (
                1.0 - attention_mask[:, None, None, :].to(dtype=hidden.dtype)
            ) * -10000.0
            for layer_module in self.encoder.encoder.layer[:-2]:
                layer_out = layer_module(hidden, attention_mask=extended_mask)
                hidden = (
                    layer_out[0] if isinstance(layer_out, tuple) else layer_out
                )

        # Yalnızca son 2 katman gradyan tutar
        hidden = hidden.detach()
        for layer_module in self.encoder.encoder.layer[-2:]:
            layer_out = layer_module(hidden, attention_mask=extended_mask)
            hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return self.head(pooled)


model = XLMRPartialFineTuner(MODEL_ADI, sinif_sayisi).to(device)
trainable_params = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
total_params = sum(p.numel() for p in model.parameters())
print(
    f"Eğitilebilir parametre: {trainable_params:,} / {total_params:,} "
    f"(%{100.0 * trainable_params / total_params:.2f})"
)

encoder_trainable = [
    p for p in model.encoder.parameters() if p.requires_grad
]
head_trainable = list(model.head.parameters())

optimizer = torch.optim.AdamW(
    [
        {
            "params": encoder_trainable,
            "lr": ENCODER_LR,
            "weight_decay": WEIGHT_DECAY,
        },
        {
            "params": head_trainable,
            "lr": HEAD_LR,
            "weight_decay": WEIGHT_DECAY,
        },
    ]
)
steps_per_epoch = (len(train_loader) + GRAD_ACCUM_STEPS - 1) // GRAD_ACCUM_STEPS
total_steps = steps_per_epoch * EPOCHS
scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=max(1, int(0.1 * total_steps)),
    num_training_steps=total_steps,
)
criterion = nn.BCEWithLogitsLoss()


@torch.no_grad()
def predict_probs(loader: DataLoader) -> np.ndarray:
    model.eval()
    all_probs: list[np.ndarray] = []
    for encoded, _ in loader:
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.vstack(all_probs)


best_f1 = -1.0
best_th = 0.26

for epoch in range(1, EPOCHS + 1):
    ep_t0 = time.time()
    model.train()
    running_loss = 0.0
    optimizer.zero_grad()

    for step, (encoded, batch_y) in enumerate(train_loader, start=1):
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        batch_y = batch_y.to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, batch_y) / GRAD_ACCUM_STEPS
        loss.backward()


        running_loss += loss.item() * GRAD_ACCUM_STEPS
        if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if step % 200 == 0 or step == len(train_loader):
            gc.collect()
            print(
                f"Epoch {epoch}/{EPOCHS} | Adım {step}/{len(train_loader)} | "
                f"Ort. Loss: {running_loss / step:.4f} | "
                f"Süre: {time.time() - ep_t0:.1f} sn"
            )

    probs = predict_probs(test_loader)
    print(f"\n--- Epoch {epoch} Test Sonuçları ---")
    for th in THRESHOLDS:
        preds = (probs >= th).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            test_labels, preds, average="micro", zero_division=0
        )
        em = accuracy_score(test_labels, preds)
        print(
            f"  Eşik {th:.2f} -> EM: {em:.4f} | P: {p:.4f} | "
            f"R: {r:.4f} | Micro-F1: {f1:.4f}"
        )
        if f1 > best_f1:
            best_f1 = float(f1)
            best_th = th
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": sinif_isimleri,
                    "best_threshold": best_th,
                    "best_micro_f1": best_f1,
                    "epoch": epoch,
                },
                BEST_MODEL_DOSYASI,
            )
    print()

gc.collect()
print(
    f"En İyi Sonuç -> Epoch bazlı en yüksek Micro-F1: {best_f1:.4f} "
    f"(Eşik: {best_th:.2f}) | Kayıt: {BEST_MODEL_DOSYASI}"
)
print(f"Toplam Çalışma Süresi: {time.time() - baslangic_zamani:.2f} saniye")
