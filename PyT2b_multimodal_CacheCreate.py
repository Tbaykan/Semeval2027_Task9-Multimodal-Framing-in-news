#Python

#1. Adım: Task 2b Multimodal Önbellek Oluşturma (PyT2b_multimodal_CacheCreate.py)
#Bu betiği bir kez çalıştırarak 4 dildeki tüm görsel, makale metni ve makale etiketlerini
#eşleştirip task2b_multimodal_cache.pt dosyasına kaydedeceksiniz:


import os
import re
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import torch
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Modelleri Yükle (CLIP-Large Görsel + XLM-RoBERTa Çok Dilli Metin)
CLIP_ID = "openai/clip-vit-large-patch14"
TEXT_ID = "xlm-roberta-base"

print(f"Görsel modeli yükleniyor: {CLIP_ID}...")
clip_processor = CLIPProcessor.from_pretrained(CLIP_ID)
clip_model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()

print(f"Metin modeli yükleniyor: {TEXT_ID}...")
text_tokenizer = AutoTokenizer.from_pretrained(TEXT_ID)
text_model = AutoModel.from_pretrained(TEXT_ID).to(device).eval()

# 2. Klasör ve Eşleştirme Ayarları
gorsel_ana_klasor = "trialdataTask2a"
metin_ana_klasor = "trialdata"
diller = ["EN", "BG", "PT", "RU"]
desteklenen_uzantilar = [".png", ".jpg", ".jpeg", ".webp", ".PNG", ".JPG", ".JPEG", ".WEBP"]

def gorsel_yolunu_bul(klasor, dosya_adi):
    tam_yol = os.path.join(klasor, dosya_adi)
    if os.path.exists(tam_yol):
        return tam_yol
    kok_ad = os.path.splitext(dosya_adi)[0]
    for uzanti in desteklenen_uzantilar:
        alternatif = os.path.join(klasor, kok_ad + uzanti)
        if os.path.exists(alternatif):
            return alternatif
    return None

def makale_etiketlerini_oku(etiket_dosyasi):
    """Makalenin ground truth span dosyasından ({DİL}_TRAIL_{no}0.txt) benzersiz çerçeve etiketlerini çeker."""
    benzersiz_etiketler = set()
    if not os.path.exists(etiket_dosyasi):
        return []
    with open(etiket_dosyasi, "r", encoding="utf-8", newline="") as f:
        for satir in f:
            temiz = satir.rstrip("\r\n")
            if not temiz:
                continue
            parcalar = temiz.split("\t")
            if len(parcalar) > 2:
                for e in parcalar[2:]:
                    if e.strip():
                        benzersiz_etiketler.add(e.strip())
    return list(benzersiz_etiketler)

matched_image_paths = []
matched_article_texts = []
matched_article_labels = []   # Makale ground truth etiketleri (Girdi bağlamı)
matched_image_targets = []    # Görsel hedef etiketleri (Tahmin edilecek Ground Truth)

for dil in diller:
    gorsel_klasoru = os.path.join(gorsel_ana_klasor, dil)
    metin_klasoru = os.path.join(metin_ana_klasor, dil)
    gorsel_etiket_dosyasi = os.path.join(gorsel_klasoru, f"{dil}_TRAIL_01.txt")

    if not os.path.exists(gorsel_etiket_dosyasi):
        print(f"Uyarı: {gorsel_etiket_dosyasi} bulunamadı.")
        continue

    with open(gorsel_etiket_dosyasi, "r", encoding="utf-8", newline="") as f:
        for satir in f:
            temiz = satir.rstrip("\r\n")
            if not temiz:
                continue

            parcalar = temiz.split("\t")
            gorsel_adi = parcalar[0].strip()
            gorsel_hedef_etiketler = [e.strip() for e in parcalar[1:] if e.strip()]

            # Dosya adından makale numarasını çıkar (Örn: EN_TRAIL_1.png -> 1)
            eslesme = re.search(r"_(\d+)(?:\.[^.]+)?$", gorsel_adi)
            if not eslesme:
                print(f"Uyarı: Numara ayrıştırılamadı -> {gorsel_adi}")
                continue
            makale_no = eslesme.group(1)

            gorsel_yolu = gorsel_yolunu_bul(gorsel_klasoru, gorsel_adi)
            makale_metin_yolu = os.path.join(metin_klasoru, f"{dil}_TRAIL_{makale_no}1.txt")
            makale_etiket_yolu = os.path.join(metin_klasoru, f"{dil}_TRAIL_{makale_no}0.txt")

            if gorsel_yolu and os.path.exists(makale_metin_yolu):
                with open(makale_metin_yolu, "r", encoding="utf-8") as mf:
                    makale_metni = mf.read().strip()
                makale_gt_etiketler = makale_etiketlerini_oku(makale_etiket_yolu)

                matched_image_paths.append(gorsel_yolu)
                matched_article_texts.append(makale_metni)
                matched_article_labels.append(makale_gt_etiketler)
                matched_image_targets.append(gorsel_hedef_etiketler)
            else:
                print(f"Uyarı: Eksik eşleşme -> {dil}/{gorsel_adi} | Metin: {os.path.exists(makale_metin_yolu)}")

print(f"Toplam eksiksiz eşleşen 3'lü (Görsel + Makale + Etiket) sayısı: {len(matched_image_paths)}")

# Hedef görsel etiketlerini kodla (Y)
target_mlb = MultiLabelBinarizer()
Y_all = target_mlb.fit_transform(matched_image_targets)

# Makale ground truth bağlam etiketlerini kodla (X_context_labels)
context_mlb = MultiLabelBinarizer()
X_context_labels_all = torch.tensor(
    context_mlb.fit_transform(matched_article_labels), dtype=torch.float32
)

# 3. Görsel ve Metin Vektörlerini Çıkar
def extract_image_features(paths):
    embs = []
    with torch.no_grad():
        for p in paths:
            img = Image.open(p).convert("RGB")
            inputs = clip_processor(images=img, return_tensors="pt").to(device)
            outputs = clip_model.get_image_features(**inputs)
            feat = outputs if isinstance(outputs, torch.Tensor) else (
                outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else outputs[0]
            )
            feat = feat / feat.norm(dim=-1, keepdim=True)
            embs.append(feat.cpu())
    return torch.cat(embs, dim=0)

def extract_text_features(texts):
    embs = []
    with torch.no_grad():
        for txt in texts:
            inputs = text_tokenizer(
                txt, return_tensors="pt", truncation=True, max_length=512, padding=True
            ).to(device)
            outputs = text_model(**inputs)
            # Mean pooling + L2 normalize
            mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            pooled = torch.sum(outputs.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
            pooled = pooled / pooled.norm(dim=-1, keepdim=True)
            embs.append(pooled.cpu())
    return torch.cat(embs, dim=0)

print("1/2: CLIP-Large görsel vektörleri çıkarılıyor...")
X_img_all = extract_image_features(matched_image_paths)

print("2/2: XLM-RoBERTa makale metni vektörleri çıkarılıyor...")
X_txt_all = extract_text_features(matched_article_texts)

# 4. Üç Katmanı Birleştir: [Görsel (768) + Makale Metni (768) + Makale GT Etiketleri (N)]
X_fused_all = torch.cat([X_img_all, X_txt_all, X_context_labels_all], dim=1)
print(
    f"Birleştirilmiş (Fused) Vektör Boyutu: {X_fused_all.shape} "
    f"(Görsel: {X_img_all.shape[1]} + Metin: {X_txt_all.shape[1]} + Bağlam Etiket: {X_context_labels_all.shape[1]})"
)

# %80 Eğitim, %20 Test olarak böl (Task 2a ile aynı random_state=42)
X_train, X_test, train_labels, test_labels = train_test_split(
    X_fused_all, Y_all, test_size=0.2, random_state=42
)

CACHE_DOSYASI = "task2b_multimodal_cache.pt"
torch.save({
    "X_train": X_train,
    "X_test": X_test,
    "train_labels": train_labels,
    "test_labels": test_labels,
    "target_classes": target_mlb.classes_,
    "context_classes": context_mlb.classes_
}, CACHE_DOSYASI)

print(f"Başarıyla kaydedildi: {CACHE_DOSYASI}")
