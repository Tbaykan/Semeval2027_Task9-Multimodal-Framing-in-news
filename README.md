**English** | [Türkçe](README.tr.md)

# Semeval2027_Task9-Multimodal-Framing-in-news
Multimodal Framing in news. Text and Image Classification with 14 class labels and compute performance with some metrics including micro F1 score.

SemEval-2027 Task 9: Analysis of Multimodal Framing in the News

Experimental scripts, feature caches, and paper artifacts for predicting 14 media frames across four languages (EN, BG, PT, RU) in news articles (Subtask 1) and accompanying news images (Subtasks 2a and 2b).

Requirements

bash
pip install torch transformers numpy scikit-learn matplotlib
Kodu dikkatli kullanın.

Expected Data Layout

• Raw dataset directory (data4LangBatch):
	• data4LangBatch/traindata/{EN,BG,PT,RU}/{HABER,LABEL} (Subtask 1 and PT fallback HABER articles)
	• data4LangBatch/traindataTask2/{EN,BG,PT,RU}/{IMAGE,HABER,LABEL} (Subtasks 2a and 2b)
• Cached .pt and .npy files are stored in the working directory or under /content/drive/MyDrive/semeval2027.

Execution Order


1. Trial Dataset (trialdata) — Subtasks 1, 2a, and 2b

• Subtask 1 baselines and 5-seed ensemble:
	• baseline_tfidf.py — TF-IDF baselines (LinearSVC / LogisticRegression)
	• PyDenseLayerkNNclsEN_Roberta_MFC_AutoModel.py — frozen encoder + projection + kNN pipeline
	• xlm-roberta-base-L2LFineTune4LangPerClassT-5-Model Multi-Seed Ensemble.py — builds xlmr_embeddings_cache.pt and runs the 5-seed MLP ensemble
• Subtask 1 prediction logs and per-class error analysis:
	• xlm-r-base_5-seed_ensemble5-Fold_PARAG.py — generates the 5-fold OOF paragraph prediction log (framing_predictions_log)
	• xlmr_ensemble_threshold_tuning_Per_Class_Err_Analysis.py — runs per-class threshold tuning and error analysis
• Subtask 2a (trialdata, image-only):
	• PyT2a_image_only_CLIP_Large_CacheCreate.py -> task2a_clip_large_cache.pt
	• PyT2a_image_only_CLIP_Large_ensemble_train_HighRecall.py
• Subtask 2b (trialdata, multimodal fusion) and image prediction logs:
	• PyT2b_multimodal_CacheCreate.py -> task2b_multimodal_cache.pt
	• PyT2b_weighted_fusion_train.py
	• PyT2a_2b_image_PARAG_20imagesAll.py — generates the comparative 20-image prediction log (task2_predictions_log)

2. Full Dataset (bigdata) — Subtask 1

1. xlm-roberta-base-L2LFineTune4LangPerClassT-5-Model Multi-Seed Ensemble_bigdata_DONUK_PCT_BCE.py — builds xlmr_embeddings_bigdata_cache.pt and saves frozen_25_test_probs.npy.
2. xlm-roberta-base_bigdata_Last2Layers_FineTune.py — fine-tunes the last 2 layers (xlmr_last2_best.pt, xlmr_last2_best_probs.npy).
3. xlmr_bigdata_blend_frozen25_and_last2.py — runs the 2-way probability blend over frozen_25_test_probs.npy and xlmr_last2_best_probs.npy.
4. xlmr_large_context_cpu_and_colab.py — trains context-aware xlm-roberta-large using article titles and ±140-character surrounding context (xlmr_large_ctx_best.pt, xlmr_large_ctx_best_probs.npy).
5. xlmr_bigdata_3way_blend_local_cpu.py — computes the 3-way probability blend (0.65 Large + 0.10 Base-FT + 0.25 Frozen-25) and saves xlmr_3way_blend_best_probs.npy.

3. Full Dataset (bigdata) — Subtasks 2a, 2b, and Blending

1. task2a_bigdata_extract_clip_large_cache_colab.py -> task2a_clip_large_bigdata_cache.pt (768-d L2-normalized CLIP-Large vectors)
2. task2a_bigdata_train_mlp_local_cpu.py -> task2a_clip_25_test_probs.npy
3. (Intermediate frozen-text version) task2b_bigdata_extract_text_cache_colab.py -> task2b_multimodal_bigdata_cache.pt, followed by task2b_bigdata_train_fusion_local_cpu.py
4. task2b_bigdata_extract_xlmr_large_ctx_cache.py — scans traindataTask2 and fallback traindata folders, filters out image files inside HABER via extension and magic-byte checks, applies the PT_M_TRAIN_doc<N> -> PT_M_DEV_doc<N> fallback for Portuguese, and outputs task2b_clip_xlmr_large_ctx_cache.pt (745 samples; 768 + 1024 + 14 + 1 = 1807 dimensions).
5. task2b_bigdata_train_fusion_large_local_cpu.py — trains TriModalFusionMLP (5 folds × 3 seeds) and reports Setting A (512 / 129) and Setting B (508 / 149) with per-language breakdowns.
6. task2_bigdata_blend_2b_and_2a_cpu.py — uses task2b_clip_xlmr_large_ctx_cache.pt alone to blend TriModalFusionMLP and ImageFrameMLP probabilities across the same 5-fold × 3-seed splits.

4. Paper Figures (300 DPI PNG)

bash
python plot_semeval_results_figures.py
python plot_trial_vs_bigdata_task2a_2b.py
python plot_task2b_lang_breakdown.py
python plot_frozen_encoder_arch_color.py
Kodu dikkatli kullanın.

Summary Test Results (Full Dataset)

• Subtask 1 (3631 / 908): 3-Way Blend (0.65 Large + 0.10 Base-FT + 0.25 Frozen-25, threshold 0.30) -> Micro-F1 0.6075, Exact Match 0.3315
• Subtask 2a — CLIP-Large: Setting A (512 / 129, threshold 0.28) -> Micro-F1 0.5174 | Setting B (508 / 149, threshold 0.26) -> Micro-F1 0.4930
• Subtask 2b — TriModalFusionMLP: Setting A (512 / 129, threshold 0.18) -> Micro-F1 0.5405 | Setting B (508 / 149, threshold 0.34) -> Micro-F1 0.4938
• Subtask 2a + 2b Blend — Setting A (512 / 129): 0.65 2b + 0.35 2a (threshold 0.18) -> Micro-F1 0.5600, Exact Match 0.3256
• Subtask 2a + 2b Blend — Setting B (508 / 149): 0.75 2b + 0.25 2a (threshold 0.34) -> Micro-F1 0.4988, Exact Match 0.3087

Overleaf Compilation

Upload main.tex, references.bib, and the 7 PNG files inside figures/, then select XeLaTeX as the compiler.
