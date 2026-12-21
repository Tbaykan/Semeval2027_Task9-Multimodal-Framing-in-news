#PYTHON
#task2b_bigdata_extract_text_cache_colab.py

import gc
from pathlib import Path
import re
import time
import numpy as np
import torch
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
IO_DIR = DRIVE_DIR if (use_cuda and DRIVE_DIR.parent.exists()) else Path(".")
IO_DIR.mkdir(parents=True, exist_ok=True)

TASK2A_CACHE = IO_DIR / "task2a_clip_large_bigdata_cache.pt"
if not TASK2A_CACHE.exists():
    TASK2A_CACHE = Path("task2a_clip_large_bigdata_cache.pt")

TASK2B_CACHE = IO_DIR / "task2b_multimodal_bigdata_cache.pt"
TEXT_MODEL_ADI = "xlm-roberta-base"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
BATCH_SIZE = 32 if use_cuda else 8
MAX_LENGTH = 256

cache2a = torch.load(TASK2A_CACHE, map_location="cpu", weights_only=False)
image_embeddings: torch.Tensor = cache2a["image_embeddings"].float()
labels: np.ndarray = np.asarray(cache2a["labels"], dtype=np.float32)
classes: list[str] = list(cache2a["classes"])
langs: list[str] = list(cache2a["langs"])
doc_ids: list[str] = list(cache2a["doc_ids"])
image_names: list[str] = list(cache2a["image_names"])

def candidate_haber_stems(lang: str, doc_id: str) -> list[str]:
    """
    Task 2a görsel gövde adını Task 2b HABER gövde adına eşler.
    EN özel kuralı: EN_doc_<N>_image -> EN_M_TRAIN_doc_<N>
    """
    candidates = [doc_id]
    if lang == "EN":
        m = re.fullmatch(r"EN_doc_(\d+)_image", doc_id, flags=re.IGNORECASE)
        if m:
            candidates.insert(0, f"EN_M_TRAIN_doc_{m.group(1)}")
        if "TRAIL" in doc_id:
            candidates.append(doc_id.replace("TRAIL", "TRIAL"))
        elif "TRIAL" in doc_id:
            candidates.append(doc_id.replace("TRIAL", "TRAIL"))
    return candidates

haber_indices: dict[str, dict[str, Path]] = {}
for lang in ("EN", "BG", "PT", "RU"):
    haber_dir = TASK2_DIR / lang / "HABER"
    idx: dict[str, Path] = {}
    if haber_dir.exists():
        for p in haber_dir.iterdir():
            if p.is_file() and p.suffix.lower() not in IMAGE_EXTS:
                idx[p.stem.lower()] = p
    haber_indices[lang] = idx

matched_indices: list[int] = []
matched_texts: list[str] = []
missing_by_lang: dict[str, int] = {l: 0 for l in ("EN", "BG", "PT", "RU")}
matched_by_lang: dict[str, int] = {l: 0 for l in ("EN", "BG", "PT", "RU")}

for i, (lang, doc_id) in enumerate(zip(langs, doc_ids)):
    idx = haber_indices.get(lang, {})
    hit: Path | None = None
    for cand in candidate_haber_stems(lang, doc_id):
        hit = idx.get(cand.lower())
        if hit is not None:
            break

    if hit is None:
        missing_by_lang[lang] = missing_by_lang.get(lang, 0) + 1
        continue

    raw_bytes = hit.read_bytes()
    if raw_bytes.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"RIFF")):
        missing_by_lang[lang] = missing_by_lang.get(lang, 0) + 1
        continue

    text = " ".join(raw_bytes.decode("utf-8", errors="replace").split())
    if not text:
        missing_by_lang[lang] = missing_by_lang.get(lang, 0) + 1
        continue

    matched_indices.append(i)
    matched_texts.append(text)
    matched_by_lang[lang] = matched_by_lang.get(lang, 0) + 1

for lang in ("EN", "BG", "PT", "RU"):
    print(
        f"[{lang}] Üçlü eşleşen (IMAGE+LABEL+HABER): {matched_by_lang[lang]} | "
        f"HABER eksik/atlanan: {missing_by_lang[lang]}"
    )
print(f"TOPLAM Task 2b örneği: {len(matched_indices)}", flush=True)

if not matched_indices:
    raise RuntimeError("Hiç IMAGE+LABEL+HABER üçlüsü eşleşmedi.")

tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_ADI)
encoder = AutoModel.from_pretrained(TEXT_MODEL_ADI).to(device)
encoder.eval()

text_chunks: list[torch.Tensor] = []
with torch.no_grad():
    for start in range(0, len(matched_texts), BATCH_SIZE):
        batch_texts = matched_texts[start : start + BATCH_SIZE]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)
        out = encoder(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(
            dim=1
        ).clamp(min=1e-9)
        pooled = pooled / pooled.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        text_chunks.append(pooled.float().cpu())

        if (start // BATCH_SIZE) % 5 == 0 or start + BATCH_SIZE >= len(matched_texts):
            print(
                f"XLM-R metin ilerleme: {min(start + BATCH_SIZE, len(matched_texts))}/{len(matched_texts)}",
                flush=True,
            )

text_embeddings = torch.cat(text_chunks, dim=0)
del encoder, tokenizer
gc.collect()
if use_cuda:
    torch.cuda.empty_cache()

sel = np.asarray(matched_indices, dtype=np.int64)
torch.save(
    {
        "image_embeddings": image_embeddings[sel],
        "text_embeddings": text_embeddings,
        "labels": labels[sel],
        "classes": classes,
        "langs": [langs[j] for j in matched_indices],
        "doc_ids": [doc_ids[j] for j in matched_indices],
        "image_names": [image_names[j] for j in matched_indices],
    },
    TASK2B_CACHE,
)
print(
    f"Kaydedildi: {TASK2B_CACHE} | Görsel: {tuple(image_embeddings[sel].shape)} | "
    f"Metin: {tuple(text_embeddings.shape)} | Süre: {time.time() - baslangic_zamani:.2f} sn"
)
