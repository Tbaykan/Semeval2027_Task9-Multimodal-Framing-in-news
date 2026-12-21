#PYTHON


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
use_cuda = torch.cuda.is_available()
if not use_cuda:
    torch.set_num_threads(4)
device = torch.device("cuda" if use_cuda else "cpu")

# Veri seti yolu: Colab'da /content/data4LangBatch/traindata, yerelde data4LangBatch/traindata
ANA_KLASOR = Path("/content/data4LangBatch/traindata")
if not ANA_KLASOR.exists():
    ANA_KLASOR = Path("data4LangBatch") / "traindata"

# Çıktı klasörü: Colab'da Drive bağlıysa Drive'a, yerelde betiğin çalıştığı klasöre yazar
DRIVE_DIR = Path("/content/drive/MyDrive/semeval2027")
OUTPUT_DIR = DRIVE_DIR if (use_cuda and DRIVE_DIR.parent.exists()) else Path(".")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_DOSYASI = OUTPUT_DIR / "xlmr_large_ctx_best.pt"
BEST_PROBS_DOSYASI = OUTPUT_DIR / "xlmr_large_ctx_best_probs.npy"

DILLER = ("EN", "BG", "PT", "RU")
MODEL_ADI = "xlm-roberta-large"

SEED = 42
CONTEXT_WINDOW = 220 if use_cuda else 140
TITLE_CHARS = 140 if use_cuda else 100
MAX_TARGET_TOKENS = 128 if use_cuda else 96
MAX_TOTAL_TOKENS = 288 if use_cuda else 192

BATCH_SIZE = 8 if use_cuda else 2
GRAD_ACCUM_STEPS = 2 if use_cuda else 8
EVAL_BATCH_SIZE = 16 if use_cuda else 4
EPOCHS = 4 if use_cuda else 3
UNFREEZE_LAST_N = 6 if use_cuda else 2
ENCODER_LR = 1.5e-5
HEAD_LR = 5e-4
WEIGHT_DECAY = 1e-2
THRESHOLDS = [0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.35]

torch.manual_seed(SEED)
np.random.seed(SEED)
if use_cuda:
    torch.cuda.manual_seed_all(SEED)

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

def build_article_context(full_text: str, start: int, end: int) -> str:
    """Hedef span dışındaki başlık + sol/sağ pencere bağlamını üretir."""
    lines = full_text.splitlines()
    first_line = lines[0].strip() if lines else ""
    title = first_line[:TITLE_CHARS]

    left_start = max(0, start - CONTEXT_WINDOW)
    right_end = min(len(full_text), end + CONTEXT_WINDOW)
    left_ctx = " ".join(full_text[left_start:start].split())
    right_ctx = " ".join(full_text[end:right_end].split())

    parts: list[str] = []
    if title and left_start > len(title):
        parts.append(title)
    if left_ctx:
        parts.append(left_ctx)
    if right_ctx:
        parts.append(right_ctx)
    return " | ".join(parts)

def veri_seti_yukle_baglamli(
    metin_dosyasi: Path, etiket_dosyasi: Path, bos_etiketleri_al: bool = True
) -> tuple[list[tuple[str, str]], list[list[str]]]:
    with open(metin_dosyasi, "r", encoding="utf-8", newline="") as f:
        tam_metin = f.read()

    items: list[tuple[str, str]] = []
    raw_labels: list[list[str]] = []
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
                    baglam = build_article_context(tam_metin, baslangic, bitis)
                    items.append((parca_metin, baglam))
                    raw_labels.append(etiketler)
    return items, raw_labels

matched_files = collect_all_language_pairs()
all_items: list[tuple[str, str]] = []
all_raw_labels: list[list[str]] = []
for _, metin_yolu, etiket_yolu in matched_files:
    it, lb = veri_seti_yukle_baglamli(
        metin_yolu, etiket_yolu, bos_etiketleri_al=True
    )
    all_items.extend(it)
    all_raw_labels.extend(lb)

mlb = MultiLabelBinarizer()
all_labels_encoded = mlb.fit_transform(all_raw_labels).astype(np.float32)
sinif_isimleri = list(mlb.classes_)
sinif_sayisi = len(sinif_isimleri)

# Önceki tüm deneylerle birebir aynı 80/20 ayrım (random_state=42)
train_items, test_items, train_labels, test_labels = train_test_split(
    all_items, all_labels_encoded, test_size=0.2, random_state=42
)
print(
    f"Cihaz: {device} | Açık katman: son {UNFREEZE_LAST_N} | "
    f"Batch: {BATCH_SIZE}x{GRAD_ACCUM_STEPS} | Train: {len(train_items)} | "
    f"Test: {len(test_items)} | Kayıt: {OUTPUT_DIR}",
    flush=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ADI)
cls_id = tokenizer.cls_token_id
sep_id = tokenizer.sep_token_id
pad_id = tokenizer.pad_token_id

class SpanContextDataset(Dataset):
    def __init__(self, items: list[tuple[str, str]], labels: np.ndarray):
        self.items = items
        self.labels = labels

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[str, str, np.ndarray]:
        span_text, ctx_text = self.items[idx]
        return span_text, ctx_text, self.labels[idx]

def collate_span_and_context(
    batch: list[tuple[str, str, np.ndarray]],
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """
    Girdi formatı: <s> hedef_span </s> </s> makale_baglami </s>
    target_mask yalnızca hedef_span token'larında 1 olur.
    """
    seqs: list[list[int]] = []
    target_masks: list[list[float]] = []
    labels = np.stack([item[2] for item in batch], axis=0)

    budget_for_ctx_base = MAX_TOTAL_TOKENS - 4
    for span_text, ctx_text, _ in batch:
        span_ids = tokenizer.encode(
            span_text,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_TARGET_TOKENS,
        )
        ctx_budget = max(0, budget_for_ctx_base - len(span_ids))
        ctx_ids = (
            tokenizer.encode(
                ctx_text,
                add_special_tokens=False,
                truncation=True,
                max_length=ctx_budget,
            )
            if (ctx_text and ctx_budget > 0)
            else []
        )

        input_ids = [cls_id] + span_ids + [sep_id, sep_id] + ctx_ids + [sep_id]
        span_count = max(1, len(span_ids))
        t_mask = (
            [0.0]
            + [1.0] * span_count
            + [0.0] * (len(input_ids) - 1 - span_count)
        )
        seqs.append(input_ids)
        target_masks.append(t_mask)

    max_len = max(len(s) for s in seqs)
    padded_ids = []
    attn_masks = []
    padded_t_masks = []
    for s, tm in zip(seqs, target_masks):
        pad_len = max_len - len(s)
        padded_ids.append(s + [pad_id] * pad_len)
        attn_masks.append([1] * len(s) + [0] * pad_len)
        padded_t_masks.append(tm + [0.0] * pad_len)

    encoded = {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
        "target_mask": torch.tensor(padded_t_masks, dtype=torch.float32),
    }
    return encoded, torch.tensor(labels, dtype=torch.float32)

train_loader = DataLoader(
    SpanContextDataset(train_items, train_labels),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_span_and_context,
    pin_memory=use_cuda,
)
test_loader = DataLoader(
    SpanContextDataset(test_items, test_labels),
    batch_size=EVAL_BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_span_and_context,
    pin_memory=use_cuda,
)

class XLMRLargeContextClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int, unfreeze_last_n: int):
        super().__init__()
        self.unfreeze_last_n = unfreeze_last_n
        self.encoder = AutoModel.from_pretrained(model_name)

        for param in self.encoder.parameters():
            param.requires_grad = False

        for layer_module in self.encoder.encoder.layer[-unfreeze_last_n:]:
            for param in layer_module.parameters():
                param.requires_grad = True

        hidden_size = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(hidden_size * 2, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(384, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Donuk alt katmanlarda autograd grafiği kurulmaz (CPU RAM koruması)
        split_idx = len(self.encoder.encoder.layer) - self.unfreeze_last_n
        with torch.no_grad():
            hidden = self.encoder.embeddings(input_ids=input_ids)
            extended_mask = (
                1.0 - attention_mask[:, None, None, :].to(dtype=hidden.dtype)
            ) * -10000.0
            for layer_module in self.encoder.encoder.layer[:split_idx]:
                layer_out = layer_module(hidden, attention_mask=extended_mask)
                hidden = (
                    layer_out[0] if isinstance(layer_out, tuple) else layer_out
                )

        hidden = hidden.detach()
        for layer_module in self.encoder.encoder.layer[split_idx:]:
            layer_out = layer_module(hidden, attention_mask=extended_mask)
            hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        t_mask = target_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        target_pool = (hidden * t_mask).sum(dim=1) / t_mask.sum(dim=1).clamp(
            min=1e-6
        )

        a_mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        global_pool = (hidden * a_mask).sum(dim=1) / a_mask.sum(dim=1).clamp(
            min=1e-6
        )

        combined = torch.cat([target_pool, global_pool], dim=-1)
        return self.head(combined)

model = XLMRLargeContextClassifier(
    MODEL_ADI, sinif_sayisi, UNFREEZE_LAST_N
).to(device)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(
    f"Eğitilebilir parametre: {trainable_params:,} / {total_params:,} "
    f"(%{100.0 * trainable_params / total_params:.2f})",
    flush=True,
)

encoder_trainable = [
    p for p in model.encoder.parameters() if p.requires_grad
]
optimizer = torch.optim.AdamW(
    [
        {
            "params": encoder_trainable,
            "lr": ENCODER_LR,
            "weight_decay": WEIGHT_DECAY,
        },
        {
            "params": list(model.head.parameters()),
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
scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

@torch.no_grad()
def predict_probs(loader: DataLoader) -> np.ndarray:
    model.eval()
    all_probs: list[np.ndarray] = []
    for encoded, _ in loader:
        input_ids = encoded["input_ids"].to(device, non_blocking=use_cuda)
        attention_mask = encoded["attention_mask"].to(
            device, non_blocking=use_cuda
        )
        target_mask = encoded["target_mask"].to(device, non_blocking=use_cuda)
        with torch.amp.autocast("cuda", enabled=use_cuda, dtype=torch.float16):
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                target_mask=target_mask,
            )
        all_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.vstack(all_probs)

best_f1 = -1.0
best_th = 0.28

for epoch in range(1, EPOCHS + 1):
    ep_t0 = time.time()
    model.train()
    running_loss = 0.0
    optimizer.zero_grad()

    for step, (encoded, batch_y) in enumerate(train_loader, start=1):
        input_ids = encoded["input_ids"].to(device, non_blocking=use_cuda)
        attention_mask = encoded["attention_mask"].to(
            device, non_blocking=use_cuda
        )
        target_mask = encoded["target_mask"].to(device, non_blocking=use_cuda)
        batch_y = batch_y.to(device, non_blocking=use_cuda)

        with torch.amp.autocast("cuda", enabled=use_cuda, dtype=torch.float16):
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                target_mask=target_mask,
            )
            loss = criterion(logits, batch_y) / GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()
        running_loss += loss.item() * GRAD_ACCUM_STEPS

        if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        if step % 100 == 0 or step == len(train_loader):
            if not use_cuda:
                gc.collect()
            print(
                f"Epoch {epoch}/{EPOCHS} | Adım {step}/{len(train_loader)} | "
                f"Ort. Loss: {running_loss / step:.4f} | "
                f"Süre: {time.time() - ep_t0:.1f} sn",
                flush=True,
            )

    probs = predict_probs(test_loader)
    print(f"\n--- Epoch {epoch} Test Sonuçları (XLM-R Large + Bağlam) ---")
    for th in THRESHOLDS:
        preds = (probs >= th).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            test_labels, preds, average="micro", zero_division=0
        )
        em = accuracy_score(test_labels, preds)
        print(
            f"  Eşik {th:.2f} -> EM: {em:.4f} | P: {p:.4f} | "
            f"R: {r:.4f} | Micro-F1: {f1:.4f}",
            flush=True,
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
            np.save(BEST_PROBS_DOSYASI, probs)
    print()

if use_cuda:
    torch.cuda.empty_cache()
gc.collect()
print(
    f"En İyi Sonuç -> Micro-F1: {best_f1:.4f} (Eşik: {best_th:.2f}) | "
    f"Kayıt: {BEST_MODEL_DOSYASI}"
)
print(f"Toplam Çalışma Süresi: {time.time() - baslangic_zamani:.2f} saniye")
