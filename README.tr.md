[English](README.md) | **Türkçe**

SemEval-2027 Task 9: Analysis of Multimodal Framing in the News

Dört dildeki (EN, BG, PT, RU) haber metinlerinde (Alt Görev 1) ve eşlik eden görsellerde (Alt Görev 2a ve 2b) 14 medya çerçevesini tahmin eden deneysel kod, önbellek ve raporlama paketi.

Gereksinimler

bash
pip install torch transformers numpy scikit-learn matplotlib
Kodu dikkatli kullanın.

Beklenen Veri Yapısı

• Ham veri dizini (data4LangBatch):
	• data4LangBatch/traindata/{EN,BG,PT,RU}/{HABER,LABEL} (Alt Görev 1 ve PT yedek HABER metinleri)
	• data4LangBatch/traindataTask2/{EN,BG,PT,RU}/{IMAGE,HABER,LABEL} (Alt Görev 2a/2b)
• .pt ve .npy dosyaları çalışma dizininde veya /content/drive/MyDrive/semeval2027 altında tutulur.

Çalıştırma Sırası


1. Deneme Veri Seti (trialdata) — Alt Görev 1, 2a ve 2b

• Alt Görev 1 temel modeller ve 5-tohumlu topluluk:
	• baseline_tfidf.py — TF-IDF temel sınıflandırıcıları (LinearSVC / LogisticRegression)
	• PyDenseLayerkNNclsEN_Roberta_MFC_AutoModel.py — donuk kodlayıcı + projeksiyon + kNN hattı
	• xlm-roberta-base-L2LFineTune4LangPerClassT-5-Model Multi-Seed Ensemble.py — xlmr_embeddings_cache.pt önbelleğini ve 5-tohumlu MLP topluluğunu çalıştırır
• Alt Görev 1 tahmin günlüğü ve sınıf bazlı hata analizi:
	• xlm-r-base_5-seed_ensemble5-Fold_PARAG.py — 5-Katlı OOF paragraf tahmin günlüğünü (framing_predictions_log) üretir
	• xlmr_ensemble_threshold_tuning_Per_Class_Err_Analysis.py — sınıf bazlı eşik optimizasyonu ve hata analizini raporlar
• Alt Görev 2a (trialdata, yalnız görsel):
	• PyT2a_image_only_CLIP_Large_CacheCreate.py -> task2a_clip_large_cache.pt
	• PyT2a_image_only_CLIP_Large_ensemble_train_HighRecall.py
• Alt Görev 2b (trialdata, çok kipli füzyon) ve görsel tahmin günlüğü:
	• PyT2b_multimodal_CacheCreate.py -> task2b_multimodal_cache.pt
	• PyT2b_weighted_fusion_train.py
	• PyT2a_2b_image_PARAG_20imagesAll.py — 20 görsellik karşılaştırmalı tahmin günlüğünü (task2_predictions_log) üretir

2. Büyük Veri Seti (bigdata) — Alt Görev 1

1. xlm-roberta-base-L2LFineTune4LangPerClassT-5-Model Multi-Seed Ensemble_bigdata_DONUK_PCT_BCE.py — xlmr_embeddings_bigdata_cache.pt önbelleğini ve frozen_25_test_probs.npy test olasılıklarını üretir.
2. xlm-roberta-base_bigdata_Last2Layers_FineTune.py — son 2 katmanı ince ayarlı modeli eğitir (xlmr_last2_best.pt, xlmr_last2_best_probs.npy).
3. xlmr_bigdata_blend_frozen25_and_last2.py — frozen_25_test_probs.npy ve xlmr_last2_best_probs.npy ile 2'li olasılık birleştirmesini çalıştırır.
4. xlmr_large_context_cpu_and_colab.py — başlık ve ±140 karakterlik çevre bağlamıyla xlm-roberta-large modelini eğitir (xlmr_large_ctx_best.pt, xlmr_large_ctx_best_probs.npy).
5. xlmr_bigdata_3way_blend_local_cpu.py — 3'lü olasılık birleştirmesini (0.65 Large + 0.10 Base-FT + 0.25 Frozen-25) hesaplar ve xlmr_3way_blend_best_probs.npy çıktısını üretir.

3. Büyük Veri Seti (bigdata) — Alt Görev 2a, 2b ve Birleştirme

1. task2a_bigdata_extract_clip_large_cache_colab.py -> task2a_clip_large_bigdata_cache.pt (768 boyutlu L2-normalize CLIP-Large vektörleri)
2. task2a_bigdata_train_mlp_local_cpu.py -> task2a_clip_25_test_probs.npy
3. (Ara donuk metin sürümü) task2b_bigdata_extract_text_cache_colab.py -> task2b_multimodal_bigdata_cache.pt, ardından task2b_bigdata_train_fusion_local_cpu.py
4. task2b_bigdata_extract_xlmr_large_ctx_cache.py — traindataTask2 ve yedek traindata klasörlerini tarar, HABER içindeki görsel dosyalarını uzantı ve bayt imzasıyla eler, PT eşleşmesinde PT_M_TRAIN_doc<N> -> PT_M_DEV_doc<N> yedeğini kullanır ve task2b_clip_xlmr_large_ctx_cache.pt dosyasını (745 örnek; 768 + 1024 + 14 + 1 = 1807 boyut) üretir.
5. task2b_bigdata_train_fusion_large_local_cpu.py — TriModalFusionMLP ağını 5 fold × 3 seed olarak eğitir ve Senaryo A (512 / 129) ile Senaryo B (508 / 149) sonuçlarını dil kırılımıyla raporlar.
6. task2_bigdata_blend_2b_and_2a_cpu.py — yalnızca task2b_clip_xlmr_large_ctx_cache.pt kullanarak TriModalFusionMLP ve ImageFrameMLP olasılıklarını aynı 5-fold × 3-seed bölmesinde harmanlar.

4. Makale Şekillerinin Üretimi (300 DPI PNG)

bash
python plot_semeval_results_figures.py
python plot_trial_vs_bigdata_task2a_2b.py
python plot_task2b_lang_breakdown.py
python plot_frozen_encoder_arch_color.py
Kodu dikkatli kullanın.

Özet Test Sonuçları (Büyük Veri Seti)

• Alt Görev 1 (3631 / 908): 3'lü Blend (0.65 Large + 0.10 Base-FT + 0.25 Frozen-25, eşik 0.30) -> Micro-F1 0.6075, Exact Match 0.3315
• Alt Görev 2a — CLIP-Large: Senaryo A (512 / 129, eşik 0.28) -> Micro-F1 0.5174 | Senaryo B (508 / 149, eşik 0.26) -> Micro-F1 0.4930
• Alt Görev 2b — TriModalFusionMLP: Senaryo A (512 / 129, eşik 0.18) -> Micro-F1 0.5405 | Senaryo B (508 / 149, eşik 0.34) -> Micro-F1 0.4938
• Alt Görev 2a + 2b Blend — Senaryo A (512 / 129): 0.65 2b + 0.35 2a (eşik 0.18) -> Micro-F1 0.5600, Exact Match 0.3256
• Alt Görev 2a + 2b Blend — Senaryo B (508 / 149): 0.75 2b + 0.25 2a (eşik 0.34) -> Micro-F1 0.4988, Exact Match 0.3087

Overleaf Derleme

main.tex, references.bib ve figures/ altındaki 7 PNG dosyası yüklendikten sonra derleyici olarak XeLaTeX seçilmelidir.
