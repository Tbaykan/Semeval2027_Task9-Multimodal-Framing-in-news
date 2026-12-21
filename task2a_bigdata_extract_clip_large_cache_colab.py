#PYTHON

#task2a_bigdata_extract_clip_large_cache_colab.py
#(Colab T4 GPU ile .pt Önbellek Çıkarıcı)

import gc
from pathlib import Path
import re
import time
import numpy as np
from PIL import Image
from sklearn.preprocessing import MultiLabelBinarizer
import torch
from transformers import CLIPModel, CLIPProcessor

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
OUTPUT_DIR = DRIVE_DIR if (use_cuda and DRIVE_DIR.parent.exists()) else Path(".")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DOSYASI = OUTPUT_DIR / "task2a_clip_large_bigdata_cache.pt"

DILLER = ("EN", "BG", "PT", "RU")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
CLIP_MODEL_ADI = "openai/clip-vit-large-patch14"
BATCH_SIZE = 32 if use_cuda else 8
INCLUDE_EMPTY_LABELS = True

VALID_FRAMES = sorted(
    {
        "Capacity_and_resources",
        "Crime_and_punishment",
        "Cultural_identity",
        "Economic",
        "External_regulation_and_reputation",
        "Fairness_and_equality",
        "Health_and_safety",
        "Legality_Constitutionality_and_jurisprudence",
        "Morality",
        "Policy_prescription_and_evaluation",
        "Political",
        "Public_opinion",
        "Quality_of_life",
        "Security_and_defense",
    }
)
VALID_FRAME_SET = set(VALID_FRAMES)

def natural_key(path: Path) -> list[int | str]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.stem)
    ]

def collect_task2a_from_subtask_txt(
    base_dir: Path = TASK2_DIR,
    languages: tuple[str, ...] = DILLER,
    include_empty: bool = INCLUDE_EMPTY_LABELS,
) -> tuple[list[dict[str, object]], list[list[str]]]:
    """
    Her dil için traindataTask2/{LANG}/LABEL/subtask2a_labels.txt satırlarını
    traindataTask2/{LANG}/IMAGE altındaki gerçek görsellerle eşleştirir.
    """
    records: list[dict[str, object]] = []
    raw_labels: list[list[str]] = []

    for lang in languages:
        image_dir = base_dir / lang / "IMAGE"
        label_file = base_dir / lang / "LABEL" / "subtask2a_labels.txt"

        if not image_dir.exists() or not label_file.exists():
            print(f"[{lang}] UYARI: Eksik yol -> {image_dir} | {label_file}")
            continue

        by_name: dict[str, Path] = {}
        by_stem: dict[str, Path] = {}
        for p in sorted(image_dir.iterdir(), key=natural_key):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                by_name[p.name.lower()] = p
                by_stem.setdefault(p.stem.lower(), p)

        text = label_file.read_bytes().decode("utf-8", errors="replace")
        matched = 0
        empty_label_count = 0
        missing_img = 0
        seen_paths: set[Path] = set()

        for raw_line in text.splitlines():
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue

            parts = [p.strip() for p in line.split("\t") if p.strip()]
            img_token = parts[0]
            frames: list[str] = []
            for field in parts[1:]:
                for tok in re.split(r"[,;\s]+", field.strip()):
                    if tok in VALID_FRAME_SET and tok not in frames:
                        frames.append(tok)

            if not frames and not include_empty:
                continue

            img_path = by_name.get(img_token.lower())
            if img_path is None:
                img_path = by_stem.get(Path(img_token).stem.lower())

            if img_path is None:
                missing_img += 1
                continue

            if img_path in seen_paths:
                continue
            seen_paths.add(img_path)

            if not frames:
                empty_label_count += 1

            records.append(
                {
                    "lang": lang,
                    "doc_id": img_path.stem,
                    "image_name": img_path.name,
                    "image_path": img_path,
                }
            )
            raw_labels.append(frames)
            matched += 1

        print(
            f"[{lang}] Eşleşen görsel: {matched} "
            f"(etiketsiz/negatif: {empty_label_count}) | "
            f"Diskte bulunamayan satır: {missing_img}"
        )

    return records, raw_labels

records, raw_labels = collect_task2a_from_subtask_txt()
if not records:
    raise RuntimeError(
        "Hiç eşleşen görsel bulunamadı. traindataTask2/{LANG}/LABEL/subtask2a_labels.txt yolunu kontrol et."
    )

mlb = MultiLabelBinarizer(classes=VALID_FRAMES)
labels_encoded = mlb.fit_transform(raw_labels).astype(np.float32)
print(
    f"TOPLAM Task 2a örneği: {len(records)} | "
    f"Sınıf sayısı: {len(mlb.classes_)} -> {list(mlb.classes_)}",
    flush=True,
)

print(f"Cihaz: {device} | Model yükleniyor: {CLIP_MODEL_ADI}", flush=True)
processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ADI)
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ADI).to(device)
clip_model.eval()

emb_chunks: list[torch.Tensor] = []
with torch.no_grad():
    for i in range(0, len(records), BATCH_SIZE):
        batch_recs = records[i : i + BATCH_SIZE]
        pil_images = []
        for rec in batch_recs:
            with Image.open(rec["image_path"]) as img:
                pil_images.append(img.convert("RGB"))

        inputs = processor(images=pil_images, return_tensors="pt").to(device)
        img_feats = clip_model.get_image_features(**inputs)
        if not isinstance(img_feats, torch.Tensor):
            img_feats = img_feats.pooler_output
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        emb_chunks.append(img_feats.float().cpu())

        if (i // BATCH_SIZE) % 5 == 0 or i + BATCH_SIZE >= len(records):
            print(
                f"CLIP-Large ilerleme: {min(i + BATCH_SIZE, len(records))}/{len(records)}",
                flush=True,
            )

image_embeddings = torch.cat(emb_chunks, dim=0)
del clip_model, processor
gc.collect()
if use_cuda:
    torch.cuda.empty_cache()

torch.save(
    {
        "image_embeddings": image_embeddings,
        "labels": labels_encoded,
        "classes": list(mlb.classes_),
        "langs": [r["lang"] for r in records],
        "doc_ids": [r["doc_id"] for r in records],
        "image_names": [r["image_name"] for r in records],
    },
    CACHE_DOSYASI,
)
print(
    f"Kaydedildi: {CACHE_DOSYASI} | Şekil: {tuple(image_embeddings.shape)} | "
    f"Toplam Süre: {time.time() - baslangic_zamani:.2f} sn"
)
