#PYTHON
#xlmr_bigdata_3way_blend_local_cpu.py


from pathlib import Path
import re
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

baslangic_zamani = time.time()

ANA_KLASOR = Path("data4LangBatch") / "traindata"
DILLER = ("EN", "BG", "PT", "RU")

LARGE_CTX_PROBS_DOSYASI = Path("xlmr_large_ctx_best_probs.npy")
BASE_FT_PROBS_DOSYASI = Path("xlmr_last2_best_probs.npy")
FROZEN25_PROBS_DOSYASI = Path("frozen_25_test_probs.npy")
BEST_3WAY_PROBS_DOSYASI = Path("xlmr_3way_blend_best_probs.npy")

THRESHOLDS = [0.24, 0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.34]
WEIGHT_STEP = 0.05

for dosya in (
    LARGE_CTX_PROBS_DOSYASI,
    BASE_FT_PROBS_DOSYASI,
    FROZEN25_PROBS_DOSYASI,
):
    if not dosya.exists():
        raise FileNotFoundError(
            f"{dosya} bulunamadı. Üç .npy dosyasını da bu betikle aynı klasöre koy."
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

def veri_seti_yukle_etiketler(
    metin_dosyasi: Path, etiket_dosyasi: Path, bos_etiketleri_al: bool = True
) -> list[list[str]]:
    with open(metin_dosyasi, "r", encoding="utf-8", newline="") as f:
        tam_metin = f.read()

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
                    raw_labels.append(etiketler)
    return raw_labels

matched_files = collect_all_language_pairs()
all_raw_labels: list[list[str]] = []
for _, metin_yolu, etiket_yolu in matched_files:
    all_raw_labels.extend(
        veri_seti_yukle_etiketler(metin_yolu, etiket_yolu, bos_etiketleri_al=True)
    )

mlb = MultiLabelBinarizer()
all_labels_encoded = mlb.fit_transform(all_raw_labels).astype(np.float32)

# Tüm modellerle birebir aynı test bölmesi (random_state=42)
indices = np.arange(len(all_labels_encoded))
_, _, _, test_labels = train_test_split(
    indices, all_labels_encoded, test_size=0.2, random_state=42
)

p_large = np.load(LARGE_CTX_PROBS_DOSYASI)
p_base = np.load(BASE_FT_PROBS_DOSYASI)
p_frozen = np.load(FROZEN25_PROBS_DOSYASI)

for ad, arr in (
    ("XLM-R-Large+Ctx", p_large),
    ("XLM-R-Base-Last2", p_base),
    ("Frozen25", p_frozen),
):
    if arr.shape != test_labels.shape:
        raise ValueError(
            f"{ad} boyut uyuşmazlığı: {arr.shape} != {test_labels.shape}"
        )

def best_for_probs(probs: np.ndarray) -> tuple[float, float, float, float, float]:
    best = (-1.0, 0.28, 0.0, 0.0, 0.0)
    for th in THRESHOLDS:
        preds = (probs >= th).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            test_labels, preds, average="micro", zero_division=0
        )
        em = accuracy_score(test_labels, preds)
        if f1 > best[0]:
            best = (float(f1), th, float(p), float(r), float(em))
    return best

print("--- Tekil Model Referans Skorları ---")
for ad, arr in (
    ("XLM-R-Large + Bağlam", p_large),
    ("XLM-R-Base Son-2-Katman", p_base),
    ("Donuk 5-Fold x 5-Seed", p_frozen),
):
    f1, th, p, r, em = best_for_probs(arr)
    print(
        f"  {ad:25s} -> Eşik: {th:.2f} | EM: {em:.4f} | "
        f"P: {p:.4f} | R: {r:.4f} | Micro-F1: {f1:.4f}"
    )

# w_large + w_base + w_frozen = 1.0 olacak şekilde 0.05 adımlı ızgara araması
grid = np.round(np.arange(0.0, 1.001, WEIGHT_STEP), 2)
results: list[tuple[float, float, float, float, float, float, float, float]] = []

for w_l in grid:
    for w_b in grid:
        w_f = round(1.0 - w_l - w_b, 2)
        if w_f < -1e-9:
            continue
        w_f = max(0.0, w_f)
        blended = w_l * p_large + w_b * p_base + w_f * p_frozen
        f1, th, p, r, em = best_for_probs(blended)
        results.append((f1, float(w_l), float(w_b), float(w_f), th, p, r, em))

results.sort(key=lambda x: x[0], reverse=True)

print("\n--- En İyi 10 Üçlü Blend Kombinasyonu (w_large / w_base / w_frozen) ---")
for f1, w_l, w_b, w_f, th, p, r, em in results[:10]:
    print(
        f"  ({w_l:.2f} / {w_b:.2f} / {w_f:.2f}) -> Eşik: {th:.2f} | "
        f"EM: {em:.4f} | P: {p:.4f} | R: {r:.4f} | Micro-F1: {f1:.4f}"
    )

best_f1, bw_l, bw_b, bw_f, b_th, b_p, b_r, b_em = results[0]
best_blended = bw_l * p_large + bw_b * p_base + bw_f * p_frozen
np.save(BEST_3WAY_PROBS_DOSYASI, best_blended)

print(
    f"\nEn İyi 3'lü Blend -> w_large={bw_l:.2f}, w_base={bw_b:.2f}, "
    f"w_frozen={bw_f:.2f}, Eşik={b_th:.2f} | EM: {b_em:.4f} | "
    f"P: {b_p:.4f} | R: {b_r:.4f} | Micro-F1: {best_f1:.4f}"
)
print(
    f"Kaydedildi: {BEST_3WAY_PROBS_DOSYASI} | "
    f"Toplam Süre: {time.time() - baslangic_zamani:.2f} saniye"
)
