# Fake Job Posting Detector

Machine learning project using the Employment Scam Aegean Dataset (EMSCAD) to classify job postings as legitimate or fraudulent. Combines a dual-view multimodal ensemble (word + char TF-IDF, metadata/style features, LightGBM, XGBoost, Calibrated Linear SVM, Logistic Regression) with a dedicated Text-Only Ensemble for short posters and screenshots, exact local explanations, modern scam safety rules, and a Streamlit web interface.

## Project Files

- `app.py` - Streamlit web app (auto-routing scanner, batch CSV scan, model evaluation, dataset stats)
- `src/download_data.py` - downloads `fake_job_postings.csv` from a public mirror
- `src/features.py` - text normalization, word/char TF-IDF, metadata/style features, and rule-based checks
- `src/ensemble.py` - `MaskedClassifier` and `WeightedBlendClassifier` wrappers
- `src/explain.py` - TreeSHAP (LightGBM/XGBoost), linear log-odds, weighted ensemble attributions, and HTML highlighting
- `src/parser.py` - TXT/PDF/DOCX/image extraction (RapidOCR + `wordninja` word-spacing recovery) and raw posting parser
- `src/train.py` - leak-free CV training, OOF ensemble weight tuning, text-only companion, ablation study, and export
- `models/` - trained models and precomputed metrics/EDA JSON files (~6.2 MB total)
- `packages.txt` - Linux apt dependencies for Streamlit Community Cloud (`libgomp1`, `libgl1`, `libglib2.0-0`)
- `requirements.txt` - pinned Python dependencies
- `.streamlit/config.toml` - Streamlit theme settings

## Setup (Linux)

```bash
sudo apt-get update
sudo apt-get install -y libgomp1 libgl1 libglib2.0-0
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate`.

To retrain from scratch:

```bash
python3 -m src.download_data   # only needed if data/fake_job_postings.csv is missing
python3 -m src.train
```

## Results (Held-out Leak-Free Test Set: 3,520 rows, 171 fraud)

Split using 5-fold `StratifiedGroupKFold` grouped by normalized `title + description` after removing 281 exact duplicates (zero text overlap between 14,079 train and 3,520 test rows). Ensemble weights and thresholds are tuned strictly on inner 3-fold out-of-fold predictions.

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Thr | Precision | Recall | F1 | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Weighted Ensemble (best) | 0.8713 +/- 0.0158 | 0.9354 | 0.9950 | 0.38 | 0.907 | 0.854 | 0.8795 | 0.0105 |
| LightGBM | 0.8493 +/- 0.0158 | 0.9301 | 0.9939 | 0.35 | 0.889 | 0.842 | 0.8649 | 0.0103 |
| Calibrated Linear SVM | 0.8392 +/- 0.0208 | 0.9081 | 0.9929 | 0.40 | 0.874 | 0.772 | 0.8199 | 0.0135 |
| XGBoost | 0.8352 +/- 0.0056 | 0.8974 | 0.9902 | 0.62 | 0.884 | 0.801 | 0.8405 | 0.0145 |
| Logistic Regression | 0.8250 +/- 0.0246 | 0.8947 | 0.9914 | 0.69 | 0.847 | 0.743 | 0.7913 | 0.0156 |
| Random Forest | 0.7447 +/- 0.0244 | 0.8022 | 0.9824 | 0.44 | 0.633 | 0.696 | 0.6630 | 0.0259 |

Ensemble weights: Calibrated Linear SVM `0.5245`, LightGBM `0.4405`, XGBoost `0.0351`.

Companion **Text-Only Ensemble** (used automatically for short flyers/posters/screenshots without portal metadata): Test PR-AUC `0.9033`, ROC-AUC `0.9853`, F1 `0.8060` (P=`0.823`, R=`0.789`, threshold `0.45`).

### Ablation (Logistic Regression, threshold = 0.50)

| Features | PR-AUC | ROC-AUC | F1 |
| :--- | :---: | :---: | :---: |
| Metadata + style only | 0.5528 | 0.9492 | 0.4702 |
| Word TF-IDF only | 0.8534 | 0.9817 | 0.7614 |
| Word + char TF-IDF + style | 0.8544 | 0.9800 | 0.7543 |
| Multimodal (All features) | 0.8947 | 0.9914 | 0.7833 |

## Dataset

Employment Scam Aegean Dataset (EMSCAD), University of the Aegean (Vidros et al., 2017). Downloaded via `https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction`.
