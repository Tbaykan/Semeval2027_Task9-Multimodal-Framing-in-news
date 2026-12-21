#python
#xlm-r-base_5-seed_ensemble5-Fold_PARAG.py

#Kod çalıştığında .py dosyasının yanında framing_predictions_log.txt
#oluşacak ve içinde her paragraf şu formatta yer alacaktır:

#text
#Paragraf 5 [EN - EN_TRAIL_11.txt]: In this increasingly difficult phase,
#the competitiveness of Germany...
#  Gerçek (GT) : ('economic', 'health and safety', 'policy prescription and evaluation',
#  'quality of life')
#  Tahmin      : ('economic', 'health and safety', 'policy prescription and evaluation')

#Bu sayede özet (abstract) için hem EN, hem BG/PT/RU dillerinden yüksek isabetli
#örnekleri hem de modelin eksik veya fazla tahmin ettiği
#(Precision/Recall farkını açıklayan) örnekleri doğrudan seçebilirsiniz.

#######
#o halde transformers veya xlm-roberta-base modelini RAM'e hiç yüklemeden,
#doğrudan diskinizdeki xlmr_embeddings_cache.pt dosyasını okuyarak
#5-Fold Cross-Validation ile tüm 119 paragrafın log dosyasını
#(framing_predictions_log.txt) sıfır bellek hatasıyla oluşturabiliriz.)
#Aşağıdaki sadeleştirilmiş sürüm yalnızca xlmr_embeddings_cache.pt
#dosyasını okur, X_train ve X_test vektörlerini orijinal sırasına göre
#birleştirir ve 5-Fold Ensemble çalıştırarak log dosyasını .py
#dosyanızın yanına kaydeder.
#######


import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DOSYASI = os.path.join(SCRIPT_DIR, "framing_predictions_log.txt")
OLD_CACHE = os.path.join(SCRIPT_DIR, "xlmr_embeddings_cache.pt")


def veri_seti_yukle(
    metin_dosyasi, etiket_dosyasi, dil, dosya_adi, bos_etiketleri_al=True
):
    with open(metin_dosyasi, "r", encoding="utf-8", newline="") as f:
        tam_metin = f.read()

    records = []
    with open(etiket_dosyasi, "r", encoding="utf-8", newline="") as f:
        for satir in f:
            temiz_satir = satir.rstrip("\r\n")
            if not temiz_satir:
                continue
            parcalar = temiz_satir.split("\t")
            if len(parcalar) >= 2:
                baslangic, bitis = int(parcalar[0]), int(parcalar[1])
                etiketler = [e.strip() for e in parcalar[2:] if e.strip()]
                parca_metin = tam_metin[baslangic:bitis].strip()
                if parca_metin and (bos_etiketleri_al or len(etiketler) > 0):
                    records.append({
                        "dil": dil,
                        "dosya": dosya_adi,
                        "text": parca_metin,
                        "labels": etiketler,
                    })
    return records


ana_klasor = os.path.join(SCRIPT_DIR, "trialdata")
diller = ["EN", "BG", "PT", "RU"]
makale_numaralari = [1, 2, 3, 4, 5]

all_records = []
for dil in diller:
    veri_klasoru = os.path.join(ana_klasor, dil)
    for no in makale_numaralari:
        metin_dosya_adi = f"{dil}_TRAIL_{no}1.txt"
        etiket_dosya_adi = f"{dil}_TRAIL_{no}0.txt"
        metin_yolu = os.path.join(veri_klasoru, metin_dosya_adi)
        etiket_yolu = os.path.join(veri_klasoru, etiket_dosya_adi)
        if os.path.exists(metin_yolu) and os.path.exists(etiket_yolu):
            recs = veri_seti_yukle(
                metin_yolu,
                etiket_yolu,
                dil,
                metin_dosya_adi,
                bos_etiketleri_al=True,
            )
            all_records.extend(recs)

all_texts = [r["text"] for r in all_records]
all_raw_labels = [r["labels"] for r in all_records]

mlb = MultiLabelBinarizer()
all_labels_encoded = mlb.fit_transform(all_raw_labels)
sinif_sayisi = len(mlb.classes_)

print(f"Toplam yüklenen paragraf sayısı (4 Dil): {len(all_texts)}")

# Diskteki xlmr_embeddings_cache.pt dosyasını doğrudan oku ve orijinal sıraya yerleştir (0 ek RAM tüketir)
if not os.path.exists(OLD_CACHE):
    raise FileNotFoundError(
        f"{OLD_CACHE} bulunamadı! Dosyanın .py ile aynı klasörde olduğunu"
        " kontrol edin."
    )

print("Diskteki xlmr_embeddings_cache.pt yükleniyor...")
old_data = torch.load(OLD_CACHE, map_location="cpu")

indices = np.arange(len(all_texts))
train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

X_all = torch.zeros(
    (len(all_texts), old_data["X_train"].shape[1]), dtype=torch.float32
)
X_all[train_idx] = old_data["X_train"].cpu()
X_all[test_idx] = old_data["X_test"].cpu()
X_all = X_all.to(device)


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


kf = KFold(n_splits=5, shuffle=True, random_state=42)
seeds = [7, 21, 42, 84, 123]
oof_probs = np.zeros_like(all_labels_encoded, dtype=np.float32)

print("5-Fold Ensemble ile tüm paragraflar için tahminler üretiliyor...")
for fold, (tr_idx, va_idx) in enumerate(kf.split(X_all)):
    X_tr = X_all[tr_idx]
    y_tr = torch.tensor(all_labels_encoded[tr_idx], dtype=torch.float32).to(
        device
    )
    X_va = X_all[va_idx]

    dataset = TensorDataset(X_tr, y_tr)
    fold_probs = np.zeros((len(va_idx), sinif_sayisi), dtype=np.float32)

    for seed in seeds:
        torch.manual_seed(seed)
        model = FastMultiLabelClassifier(num_classes=sinif_sayisi).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=2e-3, weight_decay=1e-2
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=60
        )
        loader = DataLoader(dataset, batch_size=8, shuffle=True)

        model.train()
        for _ in range(60):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            fold_probs += torch.sigmoid(model(X_va)).cpu().numpy() / len(seeds)

    oof_probs[va_idx] = fold_probs
    print(f"Fold {fold + 1}/5 tamamlandı.")

THRESHOLD = 0.45
predictions = (oof_probs >= THRESHOLD).astype(int)

precision, recall, f1, _ = precision_recall_fscore_support(
    all_labels_encoded, predictions, average="micro", zero_division=0
)
em = accuracy_score(all_labels_encoded, predictions)

tahmin_isimleri = mlb.inverse_transform(predictions)
gercek_isimler = mlb.inverse_transform(all_labels_encoded)

with open(LOG_DOSYASI, "w", encoding="utf-8") as log_f:
    log_f.write(
        "====================================================================\n"
    )
    log_f.write(
        "SEMEVAL MULTILINGUAL FRAMING PREDICTION LOG (Threshold ="
        f" {THRESHOLD})\n"
    )
    log_f.write(
        f"Toplam Paragraf: {len(all_records)} | Exact Match: {em:.4f} | "
        f"Precision: {precision:.4f} | Recall: {recall:.4f} | Micro-F1:"
        f" {f1:.4f}\n"
    )
    log_f.write(
        "====================================================================\n\n"
    )

    for idx, rec in enumerate(all_records):
        temiz_metin = rec["text"].replace("\n", " ").replace("\r", " ")
        log_f.write(
            f"Paragraf {idx + 1} [{rec['dil']} - {rec['dosya']}]:"
            f" {temiz_metin}\n"
        )
        log_f.write(f"  Gerçek (GT) : {gercek_isimler[idx]}\n")
        log_f.write(f"  Tahmin      : {tahmin_isimleri[idx]}\n")
        log_f.write("-" * 68 + "\n")

print(
    f"\nTamamlandı! Tüm tahminler şu dosyaya kaydedildi:\n{LOG_DOSYASI}"
)
print(
    f"Genel Skorlar -> Exact Match: {em:.4f} | Precision: {precision:.4f} |"
    f" Recall: {recall:.4f} | F1: {f1:.4f}"
)