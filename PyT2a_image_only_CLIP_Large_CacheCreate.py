#Python

#task2a_cache_olustur

#PyT2a_image_only_CLIP_Large_CacheCreate.py

#1. Adım: Görsel Vektörlerini Önbelleğe Alma
#Bu betiği bir kez çalıştırarak 4 dildeki tüm görselleri
#CLIP modelinden geçirip task2a_clip_large_cache.pt dosyasını oluşturuyoruz.

#Bu betiği bir kez çalıştırdığınızda görseller daha yüksek
#çözünürlüklü (224x224, patch-14) ve derin bir görsel omurgadan
#geçirilip 768 boyutlu vektörler
#halinde task2a_clip_large_cache.pt dosyasına kaydedilir:


import os
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import torch
from transformers import CLIPModel, CLIPProcessor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. CLIP Large Modelini Yükle (Daha ince görsel detayları yakalar - 768 boyut)
MODEL_ID = "openai/clip-vit-large-patch14"
print(f"{MODEL_ID} yükleniyor...")
processor = CLIPProcessor.from_pretrained(MODEL_ID)
clip_model = CLIPModel.from_pretrained(MODEL_ID).to(device)
clip_model.eval()

# 2. Klasör Yapısına Göre Veri Okuma
ana_klasor = "trialdataTask2a"
diller = ["EN", "BG", "PT", "RU"]
desteklenen_uzantilar = [".png", ".jpg", ".jpeg", ".webp", ".PNG", ".JPG", ".JPEG", ".WEBP"]


def gorsel_yolunu_bul(klasor, dosya_adi):
    tam_yol = os.path.join(klasor, dosya_adi)
    if os.path.exists(tam_yol):
        return tam_yol

    kok_ad = os.path.splitext(dosya_adi)[0]
    for uzanti in desteklenen_uzantilar:
        alternatif_yol = os.path.join(klasor, kok_ad + uzanti)
        if os.path.exists(alternatif_yol):
            return alternatif_yol
    return None


all_image_paths = []
all_raw_labels = []

for dil in diller:
    dil_klasoru = os.path.join(ana_klasor, dil)
    etiket_dosyasi = os.path.join(dil_klasoru, f"{dil}_TRAIL_01.txt")

    if not os.path.exists(etiket_dosyasi):
        print(f"Uyarı: {etiket_dosyasi} bulunamadı, atlanıyor.")
        continue

    with open(etiket_dosyasi, "r", encoding="utf-8", newline="") as f:
        for satir in f:
            temiz_satir = satir.rstrip("\r\n")
            if not temiz_satir:
                continue

            parcalar = temiz_satir.split("\t")
            gorsel_adi = parcalar[0].strip()
            etiketler = [e.strip() for e in parcalar[1:] if e.strip()]

            gorsel_yolu = gorsel_yolunu_bul(dil_klasoru, gorsel_adi)
            if gorsel_yolu:
                all_image_paths.append(gorsel_yolu)
                all_raw_labels.append(etiketler)
            else:
                print(f"Uyarı: Görsel diskte bulunamadı -> {dil}/{gorsel_adi}")

print(f"Toplam eşleşen görsel sayısı: {len(all_image_paths)}")

mlb = MultiLabelBinarizer()
all_labels_encoded = mlb.fit_transform(all_raw_labels)

train_paths, test_paths, train_labels, test_labels = train_test_split(
    all_image_paths, all_labels_encoded, test_size=0.2, random_state=42
)


# 3. Görsellerden CLIP Large Embedding Çıkarma
def get_image_embeddings(paths, batch_size=8):
    all_embs = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i: i + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt").to(device)

            outputs = clip_model.get_image_features(**inputs)

            if isinstance(outputs, torch.Tensor):
                image_features = outputs
            elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                image_features = outputs.pooler_output
            else:
                image_features = outputs[0]

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            all_embs.append(image_features.cpu())

    return torch.cat(all_embs, dim=0)


print("CLIP-Large görsel vektörleri çıkarılıyor...")
X_train = get_image_embeddings(train_paths)
X_test = get_image_embeddings(test_paths)

CACHE_DOSYASI = "task2a_clip_large_cache.pt"
torch.save({
    "X_train": X_train,
    "X_test": X_test,
    "train_labels": train_labels,
    "test_labels": test_labels,
    "classes": mlb.classes_
}, CACHE_DOSYASI)

print(f"Başarıyla kaydedildi: {CACHE_DOSYASI} (X_train: {X_train.shape}, X_test: {X_test.shape})")