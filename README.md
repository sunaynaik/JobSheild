# Fake Job Posting Detector

Machine learning project using the Employment Scam Aegean Dataset (EMSCAD) to classify job postings as legitimate or fraudulent, with a Streamlit web interface, local feature explanations, and file upload support (TXT, PDF, DOCX, PNG/JPG via RapidOCR).

## Project Files

- `app.py` - Streamlit web app (scanner, batch CSV scan, model evaluation, dataset stats)
- `src/download_data.py` - downloads `fake_job_postings.csv` from a public mirror
- `src/features.py` - text normalization, TF-IDF, metadata features, and rule-based checks
- `src/explain.py` - TreeSHAP (LightGBM) and linear log-odds explanations + text highlighting
- `src/parser.py` - text extraction from TXT/PDF/DOCX/images and raw posting parser
- `src/train.py` - training, cross-validation, ablation study, and artifact export
- `models/` - trained pipelines and precomputed metrics/EDA JSON files
- `data/fake_job_postings.csv` - EMSCAD dataset (17,880 rows)
- `.streamlit/config.toml` - Streamlit theme settings

## Setup (Linux)

If using a headless Linux machine, install the shared libraries required by LightGBM and OpenCV:

```bash
sudo apt-get update
sudo apt-get install -y libgomp1 libgl1 libglib2.0-0
```

Create a virtual environment, install dependencies, and run the app:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate` instead of `source .venv/bin/activate`.

Note: `models/` already contains the trained models so the app starts without retraining. If scikit-learn or LightGBM versions differ on your machine, retrain locally:

```bash
python3 -m src.download_data   # only needed if data/fake_job_postings.csv is missing
python3 -m src.train
```

## Methodology

1. Removed 281 exact duplicate rows (17,880 -> 17,599 rows across 15,584 unique title+description groups).
2. Split train/test with 5-fold `StratifiedGroupKFold` grouped by normalized `title + description` so duplicate text does not overlap across splits (14,079 train / 3,520 test).
3. Used 3-fold `StratifiedGroupKFold` on the training split to select the model and tune the F1 threshold without touching the test set.
4. Combined word TF-IDF (unigrams/bigrams for body and title), contact token normalization (`email`, `phone`, `url`), missingness/length/style features, and one-hot categorical metadata.

## Results (Held-out Test Set: 3,520 rows, 171 fraud)

| Model | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Threshold | Test F1 | Precision | Recall | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LightGBM (selected) | 0.8577 +/- 0.0032 | 0.9238 | 0.9935 | 0.34 | 0.8555 | 0.863 | 0.848 | 0.0109 |
| Calibrated Linear SVM | 0.8305 +/- 0.0145 | 0.8986 | 0.9919 | 0.43 | 0.8228 | 0.897 | 0.760 | 0.0137 |
| Logistic Regression | 0.8101 +/- 0.0154 | 0.8814 | 0.9905 | 0.79 | 0.7883 | 0.890 | 0.708 | 0.0180 |
| Random Forest | 0.7378 +/- 0.0268 | 0.8019 | 0.9825 | 0.48 | 0.6591 | 0.641 | 0.678 | 0.0276 |

### Ablation (Logistic Regression, threshold = 0.50)

| Features | PR-AUC | ROC-AUC | F1 |
| :--- | :---: | :---: | :---: |
| Metadata + style only | 0.5055 | 0.9507 | 0.4798 |
| Text TF-IDF only | 0.8494 | 0.9817 | 0.7500 |
| Multimodal (Text + Metadata) | 0.8814 | 0.9905 | 0.7740 |

## Dataset

Employment Scam Aegean Dataset (EMSCAD), University of the Aegean (Vidros et al., 2017). Downloaded via `https://huggingface.co/datasets/victor/real-or-fake-fake-jobposting-prediction`.
