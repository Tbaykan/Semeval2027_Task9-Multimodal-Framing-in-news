#python

import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

#Eğer trialdata içindeki etiketleriniz standart Media Frames Corpus (MFC)
#çerçeveleriyse (Economic, Political, Health_and_safety vb.), Dense ve
#KNN katmanlarını tamamen kaldırıp doğrudan AutoModelForSequenceClassification
#ile tahmin alın. Böylece 146.000 MFC verisiyle eğitilmiş ağırlıkları
#kayıpsız kullanırsınız.


# 1. Cihaz ve Model Ayarları
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "pheinisch/MediaFrame-Roberta-recall"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device)
model.eval()

# Modelin kendi etiket isimlerini kontrol edelim
print("Modelin Bildiği Etiketler:", model.config.id2label)


# 2. Dosyadan Metin ve Etiket Okuma Fonksiyonu
def veri_seti_yukle(metin_dosyasi, etiket_dosyasi, bos_etiketleri_al=True):
    with open(metin_dosyasi, "r", encoding="utf-8") as f:
        tam_metin = f.read()

    texts = []
    raw_labels = []

    with open(etiket_dosyasi, "r", encoding="utf-8") as f:
        for satir in f:
            temiz_satir = satir.rstrip("\r\n")
            if not temiz_satir:
                continue

            parcalar = temiz_satir.split("\t")
            if len(parcalar) >= 2:
                baslangic = int(parcalar[0])
                bitis = int(parcalar[1])
                etiketler = [e.strip() for e in parcalar[2:] if e.strip()]

                parca_metin = tam_metin[baslangic:bitis].strip()

                if parca_metin:
                    if bos_etiketleri_al or len(etiketler) > 0:
                        texts.append(parca_metin)
                        raw_labels.append(etiketler)

    return texts, raw_labels


# 3. Verileri Yükleme (Artık train/test ayırmaya gerek yok, tüm EN verisinde test edebiliriz)
ana_klasor = "trialdata"
diller = ["EN"]
makale_numaralari = [1, 2, 3, 4, 5]

all_texts = []
all_raw_labels = []

for dil in diller:
    veri_klasoru = os.path.join(ana_klasor, dil)
    for no in makale_numaralari:
        metin_yolu = os.path.join(veri_klasoru, f"{dil}_TRAIL_{no}1.txt")
        etiket_yolu = os.path.join(veri_klasoru, f"{dil}_TRAIL_{no}0.txt")

        if os.path.exists(metin_yolu) and os.path.exists(etiket_yolu):
            t, l = veri_seti_yukle(metin_yolu, etiket_yolu, bos_etiketleri_al=True)
            all_texts.extend(t)
            all_raw_labels.extend(l)

print(f"\nToplam test edilecek İngilizce paragraf sayısı: {len(all_texts)}")


# Etiket isimlerini standartlaştırma (ör. "Health_and_safety" vs "Health and safety")
def normalize_label(label_str):
    return label_str.lower().replace("_", " ").strip()


normalized_raw_labels = [
    [normalize_label(lbl) for lbl in lbl_list] for lbl_list in all_raw_labels
]

# Modelin id2label sözlüğündeki isimleri de aynı formata getiriyoruz
model_id2label_norm = {
    idx: normalize_label(lbl) for idx, lbl in model.config.id2label.items()
}
model_classes = [model_id2label_norm[i] for i in range(len(model_id2label_norm))]

# MultiLabelBinarizer'ı modelin kendi sınıf sırasına göre sabitliyoruz
mlb = MultiLabelBinarizer(classes=model_classes)
true_labels = mlb.fit_transform(normalized_raw_labels)


# 4. Doğrudan Model ile Tahmin Alma Fonksiyonu
def predict_frames(texts, batch_size=16, threshold=0.5):
    all_preds = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model(**encoded)
            # Çok etiketli olasılıklar için Sigmoid uyguluyoruz
            probs = torch.sigmoid(outputs.logits)
            preds = (probs >= threshold).int().cpu().numpy()
            all_preds.append(preds)

    return np.vstack(all_preds)


# Tahminleri çalıştır (Recall'u artırmak isterseniz threshold değerini 0.3 veya 0.4 yapabilirsiniz)
THRESHOLD = 0.3
predictions = predict_frames(all_texts, threshold=THRESHOLD)

tahmin_isimleri = mlb.inverse_transform(predictions)
gercek_isimler = mlb.inverse_transform(true_labels)

print("\n--- Örnek Karşılaştırmalar (İlk 5 Paragraf) ---")
for idx in range(min(5, len(all_texts))):
    print(f"Paragraf {idx+1}: {all_texts[idx][:70]}...")
    print(f"  Gerçek : {gercek_isimler[idx]}")
    print(f"  Tahmin : {tahmin_isimleri[idx]}\n")

# 5. Performans Metrikleri
precision, recall, f1, _ = precision_recall_fscore_support(
    true_labels, predictions, average="micro", zero_division=0
)

print(f"--- Sonuçlar (Threshold = {THRESHOLD}) ---")
print(
    "Tam Eşleşme Doğruluğu (Exact Match):"
    f" {accuracy_score(true_labels, predictions):.4f}"
)
print(f"Kesinlik (Precision - Micro): {precision:.4f}")
print(f"Duyarlılık (Recall - Micro): {recall:.4f}")
print(f"F1 Skoru (Micro): {f1:.4f}")


