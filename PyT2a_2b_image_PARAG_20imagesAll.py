#python

#Mevcut 16 Train / 4 Test bölümünü korurken, aynı log
#dosyasına tüm 20 görselin (BG, EN, PT, RU — 4 dilin tamamı)
#sızıntısız 5-Katlı Çapraz Doğrulama (5-Fold Out-of-Fold)
#tahminlerini ekleyen güncel kod.

#Hem orijinal 16 Train / 4 Test bölünmesini hem de
# tüm 20 görsel için 5-Fold Öncesi vs. Sonrası
# (Few-Shot / Mixup Veri Artırma) karşılaştırmasını
# tek bir dosyada birleştirip .py dosyanızla aynı
# klasöre task2_predictions_log.txt olarak kaydeden
# eksiksiz, doğrudan çalıştırılabilir kod


import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import KFold
from sklearn.preprocessing import MultiLabelBinarizer
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

TASK2A_DIR = os.path.join(SCRIPT_DIR, "trialdataTask2a")
TASK1_DIR = os.path.join(SCRIPT_DIR, "trialdata")
LOG_DOSYASI = os.path.join(SCRIPT_DIR, "task2_predictions_log.txt")
CLIP_CACHE = os.path.join(SCRIPT_DIR, "task2a_clip_large_cache.pt")
MULTIMODAL_CACHE = os.path.join(SCRIPT_DIR, "task2b_multimodal_cache.pt")

diller = ["BG", "EN", "PT", "RU"]

raw_records = []
for dil in diller:
  t2_klasor = os.path.join(TASK2A_DIR, dil)
  t1_klasor = os.path.join(TASK1_DIR, dil)
  etiket_dosyasi = os.path.join(t2_klasor, f"{dil}_TRAIL_01.txt")
  if os.path.exists(etiket_dosyasi):
    with open(etiket_dosyasi, "r", encoding="utf-8") as f:
      for satir in f:
        temiz = satir.rstrip("\r\n")
        if not temiz:
          continue
        parcalar = temiz.split("\t")
        img_dosya_adi = parcalar[0].strip()
        img_labels = [e.strip() for e in parcalar[1:] if e.strip()]
        kok_ad = os.path.splitext(img_dosya_adi)[0]
        art_text_yolu = os.path.join(t1_klasor, f"{kok_ad}1.txt")
        art_snippet = ""
        if os.path.exists(art_text_yolu):
          with open(art_text_yolu, "r", encoding="utf-8") as af:
            art_snippet = af.read().replace("\n", " ")[:120]
        raw_records.append({
            "id": kok_ad,
            "dil": dil,
            "img_file": img_dosya_adi,
            "img_labels": img_labels,
            "art_snippet": art_snippet,
        })

c2a = torch.load(CLIP_CACHE, map_location="cpu", weights_only=False)
c2b = torch.load(MULTIMODAL_CACHE, map_location="cpu", weights_only=False)

target_classes = list(c2b["target_classes"])
mlb = MultiLabelBinarizer(classes=target_classes)
Y_raw = mlb.fit_transform([r["img_labels"] for r in raw_records])

X_2a_all = torch.cat([c2a["X_train"], c2a["X_test"]], dim=0)
X_2b_all = torch.cat([c2b["X_train"], c2b["X_test"]], dim=0)
Y_all_ordered = np.vstack([c2b["train_labels"], c2b["test_labels"]])

matched_all_records = []
used_indices = set()
for row_lbl in Y_all_ordered:
  for idx, r_row in enumerate(Y_raw):
    if idx not in used_indices and np.array_equal(row_lbl, r_row):
      matched_all_records.append(raw_records[idx])
      used_indices.add(idx)
      break

matched_test_records = matched_all_records[16:]


class MultimodalFusionClassifier(nn.Module):

  def __init__(self, input_dim, hidden_dim=512, num_classes=10):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.LayerNorm(hidden_dim // 2),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(hidden_dim // 2, num_classes),
    )

  def forward(self, x):
    return self.net(x)


def augment_rare_classes(X_tr, y_tr_np, target_min_samples=3):
  X_aug_list = [X_tr]
  y_aug_list = [y_tr_np]
  num_classes = y_tr_np.shape[1]
  np.random.seed(42)
  torch.manual_seed(42)
  for c in range(num_classes):
    pos_indices = np.where(y_tr_np[:, c] == 1)[0]
    count = len(pos_indices)
    if 0 < count < target_min_samples:
      needed = target_min_samples - count
      for _ in range(needed):
        base_idx = np.random.choice(pos_indices)
        rand_idx = np.random.randint(0, len(X_tr))
        syn_x = 0.85 * X_tr[base_idx] + 0.15 * X_tr[rand_idx]
        syn_x = syn_x + torch.randn_like(syn_x) * 0.02
        syn_y = np.zeros((1, num_classes), dtype=y_tr_np.dtype)
        syn_y[0, c] = 1
        X_aug_list.append(syn_x.unsqueeze(0))
        y_aug_list.append(syn_y)
  return torch.cat(X_aug_list, dim=0), np.vstack(y_aug_list)


def predict_probs_single_split(
    X_train_raw, train_labels, X_test_raw, use_aug=False
):
  X_tr = X_train_raw.float()
  y_tr_np = train_labels
  if use_aug:
    X_tr, y_tr_np = augment_rare_classes(X_tr, y_tr_np, target_min_samples=3)
  X_train = X_tr.to(device)
  X_test = X_test_raw.float().to(device)
  sinif_sayisi = y_tr_np.shape[1]
  giris_boyutu = X_train.shape[1]
  pos_counts = np.sum(y_tr_np, axis=0)
  neg_counts = len(y_tr_np) - pos_counts
  pos_weights = np.sqrt(neg_counts / np.maximum(pos_counts, 1.0))
  pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32).to(device)
  seeds = [7, 21, 42, 84, 123]
  ensemble_probs = np.zeros((len(X_test), sinif_sayisi), dtype=np.float32)
  dataset = TensorDataset(
      X_train, torch.tensor(y_tr_np, dtype=torch.float32).to(device)
  )
  for seed in seeds:
    torch.manual_seed(seed)
    model = MultimodalFusionClassifier(
        input_dim=giris_boyutu, num_classes=sinif_sayisi
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1.5e-3, weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    model.train()
    for _ in range(80):
      for batch_x, batch_y in loader:
        optimizer.zero_grad()
        loss = criterion(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()
      scheduler.step()
    model.eval()
    with torch.no_grad():
      ensemble_probs += torch.sigmoid(model(X_test)).cpu().numpy() / len(seeds)
  return ensemble_probs


def apply_threshold(probs, threshold):
  preds = (probs >= threshold).astype(int)
  for i in range(len(preds)):
    if preds[i].sum() == 0:
      preds[i, np.argmax(probs[i])] = 1
  return preds


print("1/3: Orijinal dengeli split (16 Train / 4 Test) calistiriliyor...")
probs_2a_split = predict_probs_single_split(
    c2a["X_train"], c2a["train_labels"], c2a["X_test"], use_aug=False
)
probs_2b_split = predict_probs_single_split(
    c2b["X_train"], c2b["train_labels"], c2b["X_test"], use_aug=False
)

preds_2a_split = apply_threshold(probs_2a_split, threshold=0.45)
preds_2b_split = apply_threshold(probs_2b_split, threshold=0.25)

y_test_true = c2b["test_labels"]
p2a, r2a, f1_2a, _ = precision_recall_fscore_support(
    y_test_true, preds_2a_split, average="micro", zero_division=0
)
em_2a = accuracy_score(y_test_true, preds_2a_split)

p2b, r2b, f1_2b, _ = precision_recall_fscore_support(
    y_test_true, preds_2b_split, average="micro", zero_division=0
)
em_2b = accuracy_score(y_test_true, preds_2b_split)

print("2/3: Tum 20 gorsel icin 5-Fold hesaplaniyor...")
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_probs_2a_raw = np.zeros_like(Y_all_ordered, dtype=np.float32)
oof_probs_2b_raw = np.zeros_like(Y_all_ordered, dtype=np.float32)
oof_probs_2b_aug = np.zeros_like(Y_all_ordered, dtype=np.float32)

for fold, (tr_idx, va_idx) in enumerate(kf.split(X_2a_all)):
  oof_probs_2a_raw[va_idx] = predict_probs_single_split(
      X_2a_all[tr_idx], Y_all_ordered[tr_idx], X_2a_all[va_idx], use_aug=False
  )
  oof_probs_2b_raw[va_idx] = predict_probs_single_split(
      X_2b_all[tr_idx], Y_all_ordered[tr_idx], X_2b_all[va_idx], use_aug=False
  )
  oof_probs_2b_aug[va_idx] = predict_probs_single_split(
      X_2b_all[tr_idx], Y_all_ordered[tr_idx], X_2b_all[va_idx], use_aug=True
  )
  print(f"  Fold {fold + 1}/5 tamamlandi.")

preds_2a_oof = apply_threshold(oof_probs_2a_raw, threshold=0.45)
preds_2b_oof_raw = apply_threshold(oof_probs_2b_raw, threshold=0.25)
preds_2b_oof_aug = apply_threshold(oof_probs_2b_aug, threshold=0.25)

p2a_oof, r2a_oof, f1_2a_oof, _ = precision_recall_fscore_support(
    Y_all_ordered, preds_2a_oof, average="micro", zero_division=0
)
em_2a_oof = accuracy_score(Y_all_ordered, preds_2a_oof)

p2b_raw, r2b_raw, f1_2b_raw, _ = precision_recall_fscore_support(
    Y_all_ordered, preds_2b_oof_raw, average="micro", zero_division=0
)
em_2b_raw = accuracy_score(Y_all_ordered, preds_2b_oof_raw)

p2b_aug, r2b_aug, f1_2b_aug, _ = precision_recall_fscore_support(
    Y_all_ordered, preds_2b_oof_aug, average="micro", zero_division=0
)
em_2b_aug = accuracy_score(Y_all_ordered, preds_2b_oof_aug)

print("3/3: Log dosyasi yaziliyor...")
satirlar = [
    "BOLUM 1: ORIJINAL DENGELI SPLIT SONUCLARI (16 TRAIN / 4 TEST)",
    (
        f"Task 2a (th=0.45) -> EM: {em_2a:.4f} | P: {p2a:.4f} | R: {r2a:.4f} |"
        f" Micro-F1: {f1_2a:.4f}"
    ),
    (
        f"Task 2b (th=0.25) -> EM: {em_2b:.4f} | P: {p2b:.4f} | R: {r2b:.4f} |"
        f" Micro-F1: {f1_2b:.4f}"
    ),
    "",
]

gt_split_names = mlb.inverse_transform(y_test_true)
p2a_split_names = mlb.inverse_transform(preds_2a_split)
p2b_split_names = mlb.inverse_transform(preds_2b_split)

for idx in range(len(y_test_true)):
  rec = matched_test_records[idx]
  satirlar.extend([
      f"Test Gorsel {idx + 1} [{rec['dil']} - {rec['img_file']}]",
      f"  Haber Ozeti          : {rec['art_snippet']}...",
      f"  Gercek (Image GT)    : {gt_split_names[idx]}",
      f"  Task 2a (Sadece Img) : {p2a_split_names[idx]}",
      f"  Task 2b (Multimodal) : {p2b_split_names[idx]}",
      "",
  ])

satirlar.extend([
    "BOLUM 2: TUM 20 GORSEL 5-FOLD STRES TESTI (ONCESI vs FEW-SHOT MIXUP)",
    (
        f"Task 2a (Ham 5-Fold)               -> EM: {em_2a_oof:.4f} | P:"
        f" {p2a_oof:.4f} | R: {r2a_oof:.4f} | Micro-F1: {f1_2a_oof:.4f}"
    ),
    (
        f"Task 2b (Ham 5-Fold - Oncesi)      -> EM: {em_2b_raw:.4f} | P:"
        f" {p2b_raw:.4f} | R: {r2b_raw:.4f} | Micro-F1: {f1_2b_raw:.4f}"
    ),
    (
        f"Task 2b (Few-Shot Mixup - Sonrasi) -> EM: {em_2b_aug:.4f} | P:"
        f" {p2b_aug:.4f} | R: {r2b_aug:.4f} | Micro-F1: {f1_2b_aug:.4f}"
    ),
    "",
])

gt_all_names = mlb.inverse_transform(Y_all_ordered)
p2a_all_names = mlb.inverse_transform(preds_2a_oof)
p2b_raw_names = mlb.inverse_transform(preds_2b_oof_raw)
p2b_aug_names = mlb.inverse_transform(preds_2b_oof_aug)

for idx, rec in enumerate(matched_all_records):
  satirlar.extend([
      f"Gorsel {idx + 1:02d} [{rec['dil']} - {rec['img_file']}]",
      f"  Haber Ozeti              : {rec['art_snippet']}...",
      f"  Gercek (Image GT)        : {gt_all_names[idx]}",
      f"  Task 2a (Sadece Gorsel)  : {p2a_all_names[idx]}",
      f"  Task 2b (Ham 5-Fold)     : {p2b_raw_names[idx]}",
      f"  Task 2b (Few-Shot Mixup) : {p2b_aug_names[idx]}",
      "",
  ])

with open(LOG_DOSYASI, "w", encoding="utf-8") as log_f:
  log_f.write("\n".join(satirlar))

print(f"Tamamlandi! Log dosyasi kaydedildi: {LOG_DOSYASI}")
print(f"Bolum 1 -> Task 2a F1: {f1_2a:.4f} | Task 2b F1: {f1_2b:.4f}")
print(
    f"Bolum 2 -> Oncesi F1: {f1_2b_raw:.4f} | Few-Shot Mixup F1:"
    f" {f1_2b_aug:.4f}"
)