# Data Directory

This directory is intentionally excluded from version control.

## Required setup

1. Download the [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (2,484 resumes, 25 categories).
2. Place `Resume.csv` in `data/raw/`.
3. Train the baseline: `python tests/test_classifier.py` — this saves the fitted model and TF-IDF vectorizer to `data/processed/`, which the benchmark and app require.

The dataset is not redistributed here for licensing and privacy reasons — the resumes contain real individuals' information.

Resumes for screening are uploaded directly through the Streamlit app (`streamlit run app.py`); no files need to be pre-placed here for normal use.
