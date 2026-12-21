#python


import os
import time
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

# Hiç pozitif örneği olmayan nadir sınıflar için uyarıları gizle
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)

baslangic_zamani = time.time()


def veri_seti_yukle(metin_dosyasi, etiket_dosyasi, bos_etiketleri_al=True):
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
                baslangic, bitis = int(parcalar[0]), int(parcalar[1])
                etiketler = [e.strip() for e in parcalar[2:] if e.strip()]
                parca_metin = tam_metin[baslangic:bitis].strip()
                if parca_metin and (bos_etiketleri_al or len(etiketler) > 0):
                    texts.append(parca_metin)
                    raw_labels.append(etiketler)
    return texts, raw_labels


# 1. Veri Yükleme (Mevcut kodunuzla birebir aynı)
ana_klasor = "trialdata"
diller = ["EN", "BG", "PT", "RU"]
makale_numaralari = [1, 2, 3, 4, 5]

all_texts, all_raw_labels = [], []
for dil in diller:
    veri_klasoru = os.path.join(ana_klasor, dil)
    for no in makale_numaralari:
        metin_yolu = os.path.join(veri_klasoru, f"{dil}_TRAIL_{no}1.txt")
        etiket_yolu = os.path.join(veri_klasoru, f"{dil}_TRAIL_{no}0.txt")
        if os.path.exists(metin_yolu) and os.path.exists(etiket_yolu):
            t, l = veri_seti_yukle(metin_yolu, etiket_yolu, bos_etiketleri_al=True)
            all_texts.extend(t)
            all_raw_labels.extend(l)

mlb = MultiLabelBinarizer()
all_labels_encoded = mlb.fit_transform(all_raw_labels)

# Aynı random_state=42 ile bölerek XLM-R modelinizle birebir aynı test setini elde ediyoruz
train_texts, test_texts, train_labels, test_labels = train_test_split(
    all_texts, all_labels_encoded, test_size=0.2, random_state=42
)

# 2. TF-IDF Vektörleştirme (Çok dilli metinler için kelime + karakter n-gramları)
tfidf = TfidfVectorizer(
    ngram_range=(1, 2), max_features=15000, sublinear_tf=True
)
X_train_tfidf = tfidf.fit_transform(train_texts)
X_test_tfidf = tfidf.transform(test_texts)

# 3. BASELINE MODEL A: TF-IDF + Logistic Regression (Olasılık tabanlı)
print("--- BASELINE 1: TF-IDF + Logistic Regression ---")
lr_model = OneVsRestClassifier(
    LogisticRegression(max_iter=1000, class_weight="balanced", C=2.0)
)
lr_model.fit(X_train_tfidf, train_labels)
lr_probs = lr_model.predict_proba(X_test_tfidf)

for th in [0.30, 0.35, 0.40, 0.45, 0.50]:
    preds = (lr_probs >= th).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        test_labels, preds, average="micro", zero_division=0
    )
    em = accuracy_score(test_labels, preds)
    print(
        f"Eşik {th:.2f} -> Exact Match: {em:.4f} | Precision: {p:.4f} | Recall:"
        f" {r:.4f} | F1: {f1:.4f}"
    )

# 4. BASELINE MODEL B: TF-IDF + LinearSVC (Karar sınırı tabanlı)
print("\n--- BASELINE 2: TF-IDF + LinearSVC ---")
svc_model = OneVsRestClassifier(
    LinearSVC(class_weight="balanced", random_state=42)
)
svc_model.fit(X_train_tfidf, train_labels)
svc_preds = svc_model.predict(X_test_tfidf)

p, r, f1, _ = precision_recall_fscore_support(
    test_labels, svc_preds, average="micro", zero_division=0
)
em = accuracy_score(test_labels, svc_preds)
print(
    f"Varsayılan -> Exact Match: {em:.4f} | Precision: {p:.4f} | Recall:"
    f" {r:.4f} | F1: {f1:.4f}"
)

print(f"\nToplam Çalışma Süresi: {time.time() - baslangic_zamani:.2f} saniye")