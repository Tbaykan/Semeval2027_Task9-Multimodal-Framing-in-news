#PYTHON
#task2b_bigdata_extract_xlmr_large_ctx_cache.py

#1. Adım — xlmr_large_ctx_best.pt ile 1024 Boyutlu Metin + 14
#Boyutlu Çerçeve Önbelleği (task2b_bigdata_extract_xlmr_large_ctx_cache.py)

import gc
from pathlib import Path
import re
import time
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

baslangic_zamani = time.time()
use_cuda = torch.cuda.is_available()
if not use_cuda:
    torch.set_num_threads(4)
device = torch.device("cuda" if use_cuda else "cpu")

ROOT_DATA = Path("/content/data4LangBatch")
if not ROOT_DATA.exists():
    ROOT_DATA = Path("data4LangBatch")
TASK2_DIR = ROOT_DATA / "traindataTask2"

DRIVE_DIR = Path("/content/drive/MyDrive/semeval2027")
IO_DIR = DRIVE_DIR if DRIVE_DIR.exists() else Path(".")

def resolve_file(filename: str) -> Path:
    for p in (IO_DIR / filename, Path(filename), DRIVE_DIR / filename):
        if p.exists():
            return p
    raise FileNotFoundError(f"{filename} bulunamadı.")

TASK2A_CACHE = resolve_file("task2a_clip_large_bigdata_cache.pt")
LARGE_CKPT_PATH = resolve_file("xlmr_large_ctx_best.pt")
OUT_CACHE = IO_DIR / "task2b_clip_xlmr_large_ctx_cache.pt"

MODEL_ADI = "xlm-roberta-large"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_LENGTH = 288
BATCH_SIZE = 32 if use_cuda else 8

cache2a = torch.load(TASK2A_CACHE, map_location="cpu", weights_only=False)
image_embeddings: torch.Tensor = cache2a["image_embeddings"].float()
labels: np.ndarray = np.asarray(cache2a["labels"], dtype=np.float32)
classes: list[str] = list(cache2a["classes"])
langs: list[str] = list(cache2a["langs"])
doc_ids: list[str] = list(cache2a["doc_ids"])
image_names: list[str] = list(cache2a["image_names"])

def compact_key(s: str) -> str:
    s = s.lower()
    s = re.sub(r"_image$", "", s)
    s = s.replace("trail", "trial")
    return re.sub(r"[\s_\-]+", "", s)

def candidate_keys(lang: str, doc_id: str) -> list[str]:
    keys = [compact_key(doc_id)]
    low = doc_id.lower()
    if lang == "EN":
        m = re.fullmatch(r"en_doc_(\d+)_image", low)
        if m:
            keys.insert(0, compact_key(f"EN_M_TRAIN_doc_{m.group(1)}"))
    elif lang == "PT":
        m = re.fullmatch(r"pt_m_train_doc(\d+)", low)
        if m:
            n = m.group(1)
            keys.append(compact_key(f"PT_M_DEV_doc{n}"))
    return keys

haber_indices: dict[str, dict[str, Path]] = {}
for lang in ("EN", "BG", "PT", "RU"):
    idx: dict[str, Path] = {}
    for base_root in (TASK2_DIR, ROOT_DATA / "traindata"):
        haber_dir = base_root / lang / "HABER"
        if not haber_dir.exists():
            continue
        for p in haber_dir.iterdir():
            if p.is_file() and p.suffix.lower() not in IMAGE_EXTS:
                idx.setdefault(compact_key(p.stem), p)
    haber_indices[lang] = idx

texts: list[str] = []
has_text = np.zeros(len(doc_ids), dtype=np.float32)
matched_by_lang = {l: 0 for l in ("EN", "BG", "PT", "RU")}
missing_by_lang = {l: 0 for l in ("EN", "BG", "PT", "RU")}

for i, (lang, doc_id) in enumerate(zip(langs, doc_ids)):
    idx = haber_indices.get(lang, {})
    hit: Path | None = None
    for k in candidate_keys(lang, doc_id):
        if k in idx:
            hit = idx[k]
            break

    txt = ""
    if hit is not None:
        raw = hit.read_bytes()
        if not raw.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"RIFF")):
            txt = " ".join(raw.decode("utf-8", errors="replace").split())

    if txt:
        texts.append(txt[:1600])
        has_text[i] = 1.0
        matched_by_lang[lang] = matched_by_lang.get(lang, 0) + 1
    else:
        texts.append("")
        missing_by_lang[lang] = missing_by_lang.get(lang, 0) + 1

for lang in ("EN", "BG", "PT", "RU"):
    print(
        f"[{lang}] HABER eşleşen: {matched_by_lang[lang]} | "
        f"Eksik (sıfır vektör): {missing_by_lang[lang]}"
    )

class XLMRLargeContextClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(hidden_size * 2, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(384, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = outputs.last_hidden_state
        a_mask = attention_mask.unsqueeze(-1).to(dtype=seq.dtype)
        pooled = (seq * a_mask).sum(dim=1) / a_mask.sum(dim=1).clamp(min=1e-6)
        combined = torch.cat([pooled, pooled], dim=-1)
        logits = self.head(combined)
        return pooled, logits

tokenizer = AutoTokenizer.from_pretrained(MODEL_ADI)
model = XLMRLargeContextClassifier(MODEL_ADI, len(classes)).to(device)
ckpt = torch.load(LARGE_CKPT_PATH, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()
print(f"Yüklendi: {LARGE_CKPT_PATH} (Cihaz: {device})", flush=True)

txt_embs = torch.zeros((len(texts), 1024), dtype=torch.float32)
txt_probs = torch.zeros((len(texts), len(classes)), dtype=torch.float32)
valid_indices = [i for i, flag in enumerate(has_text) if flag > 0.5]

with torch.no_grad():
    for s in range(0, len(valid_indices), BATCH_SIZE):
        batch_ids = valid_indices[s : s + BATCH_SIZE]
        batch_texts = [texts[idx] for idx in batch_ids]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", enabled=use_cuda, dtype=torch.float16):
            pooled, logits = model(enc["input_ids"], enc["attention_mask"])
        pooled = pooled.float()
        pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        probs = torch.sigmoid(logits.float())
        txt_embs[batch_ids] = pooled.cpu()
        txt_probs[batch_ids] = probs.cpu()

        if (s // BATCH_SIZE) % 5 == 0 or s + BATCH_SIZE >= len(valid_indices):
            print(
                f"XLM-R-Large ilerleme: {min(s + BATCH_SIZE, len(valid_indices))}/{len(valid_indices)}",
                flush=True,
            )

del model, tokenizer, ckpt
gc.collect()
if use_cuda:
    torch.cuda.empty_cache()

torch.save(
    {
        "image_embeddings": image_embeddings,
        "text_embeddings": txt_embs,
        "text_frame_probs": txt_probs,
        "has_text": has_text,
        "labels": labels,
        "classes": classes,
        "langs": langs,
        "doc_ids": doc_ids,
        "image_names": image_names,
    },
    OUT_CACHE,
)
print(
    f"Kaydedildi: {OUT_CACHE} | Görsel: {tuple(image_embeddings.shape)} | "
    f"Metin: {tuple(txt_embs.shape)} | Çerçeve Olasılık: {tuple(txt_probs.shape)} | "
    f"Süre: {time.time() - baslangic_zamani:.2f} sn"
)
