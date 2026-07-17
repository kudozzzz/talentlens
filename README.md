# TalentLens — Semantic Resume Screening with Explainable AI

An AI-powered resume screening system that ranks candidates by **meaning, not keywords** — using sentence-transformer embeddings, multi-dimensional scoring, and per-decision SHAP explainability. Built as a final-year B.Tech (CSE–AIML) major project at Manipal University Jaipur, developed during an internship at TSP Tech.

> **Core thesis:** keyword-based screening (TF-IDF / ATS keyword filters) silently rejects qualified candidates who describe the same skills in different words. Semantic matching does not.

---

## Headline Results

### 1. Semantic matching captures 10.6× more similarity than TF-IDF on synonym pairs

On an 8-pair synonym sensitivity test (e.g., *"ML engineer"* vs *"machine learning developer"*), the semantic system averaged a similarity of **0.604** while TF-IDF averaged **0.057** — and TF-IDF scored **exactly 0.0 on 7 of the 8 pairs**, because no literal token overlapped.

| Metric | Semantic (MiniLM) | TF-IDF |
|---|---|---|
| Mean similarity (8 synonym pairs) | **0.604** | 0.0568 |
| Pairs scored 0.0 | 0 / 8 | **7 / 8** |

Reproduce with: `python tests/synonym_sensitivity.py`

### 2. The same resume: Shortlisted vs Rejected

A single real resume evaluated by both systems:

| System | Score | Verdict |
|---|---|---|
| TalentLens (semantic, multi-dimensional) | **69.83 / 100** | Shortlisted |
| Random Forest on TF-IDF (baseline) | 0.14 probability | **Rejected** |

This is the practical cost of keyword matching: a qualified candidate discarded because their vocabulary didn't match the job description's.

### 3. Explainability surfaces hidden bias in the baseline

SHAP analysis of the Random Forest baseline found that the word **"learning" pushed a candidate toward rejection** for an IT role (SHAP −0.00348) — an arbitrary, indefensible signal that a keyword model learned from data. Every TalentLens decision ships with a SHAP-style breakdown so reviewers can see *why* a score was produced.

### 4. Why accuracy is a misleading metric here

The Random Forest baseline reports **97.18% accuracy** — but only **58.33% recall** on the shortlist class. With imbalanced data, a model can look excellent while missing over 40% of qualified candidates. TalentLens uses `class_weight="balanced"`, stratified splits, and reports recall explicitly.

---

## What TalentLens Does

1. **Parses** PDF resumes (PyMuPDF)
2. **Extracts** structured sections — skills, experience, education, projects (spaCy)
3. **Matches** resume content against job descriptions in embedding space (sentence-transformers, `all-MiniLM-L6-v2`)
4. **Scores** candidates across four calibrated dimensions with role-aware weights
5. **Explains** every decision (SHAP)
6. **Generates candidate feedback** — a gap report telling the applicant what was missing, not just a silent rejection
7. **Serves** results through a Streamlit dashboard with ranked candidate cards, dimension bars, and a semantic-vs-baseline verdict comparison

### Scoring design decisions (the interesting parts)

- **Education is rule-based, not cosine.** Embedding similarity scored "B.Tech CSE" against "Bachelor's in Computer Science" at 0.30 — unacceptable. A degree-level hierarchy plus field-synonym groups handles this correctly.
- **Projects use a bonus model** — `min(semantic + 0.35 × keyword, 1.0)` — instead of a blend, so resumes that demonstrate skills implicitly aren't penalized.
- **Experience** blends 50% semantic similarity with 50% years-ratio when a numeric requirement is parseable from the JD.
- **Per-dimension min-max calibration** maps raw similarities to interpretable 0–100 scores; shortlist threshold is 60/100.

## Architecture

```
resume.pdf ──▶ parser ──▶ extractor ──▶ matcher ──▶ scorer ──▶ explainer ──▶ feedback
 (PyMuPDF)      (spaCy)    (sections)    (MiniLM      (4-dim,     (SHAP)      (gap
                                         embeddings)  calibrated)             report)
                                              │
                                              ▼
                                    Streamlit dashboard (app.py)
```

Repository layout:

```
src/            core pipeline modules (parser, extractor, matcher, scorer,
                classifier, explainer, feedback)
tests/          per-module test scripts + synonym_sensitivity.py benchmark
app.py          Streamlit dashboard — the entry point; runs the full pipeline
```

## Screenshots

*(Place images in `docs/screenshots/` — dashboard, SHAP breakdown, synonym test output.)*

![Dashboard — ranked candidates](docs/screenshots/UI1.png)
![Dashboard — dimension breakdown](docs/screenshots/ui2.png)
![Synonym sensitivity test](docs/screenshots/synonym.png)
![SHAP explanation](docs/screenshots/explainer.png)

## Setup

Requires **Python 3.11** (Windows-tested).

```bash
python -m venv ats_env
ats_env\Scripts\activate        # Windows
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**Dataset (required — trains the baseline and generates cached artifacts):** the [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (2,484 resumes, 25 categories) is **not redistributed in this repo** for licensing and privacy reasons. Download it from Kaggle, place `Resume.csv` under `data/raw/`, then run:

```bash
python tests/test_classifier.py
```

This trains the Random Forest baseline and saves the fitted TF-IDF vectorizer and model to `data/processed/`. **Run this once before the benchmark or the app** — both depend on these artifacts, which are intentionally not committed.

On first run, sentence-transformers downloads the `all-MiniLM-L6-v2` model (~90MB) automatically.

## Usage

```bash
# 1. Train the baseline (one-time; requires Resume.csv in data/raw/ — see Setup)
python tests/test_classifier.py

# 2. Reproduce the headline benchmark
python tests/synonym_sensitivity.py

# 3. Launch the app (runs the full pipeline: parse → extract → match → score → explain)
streamlit run app.py

# Individual module tests
python tests/test_parser.py
python tests/test_matcher.py
python tests/test_scorer.py
```

## Origin: From RPA Proof-of-Concept to Semantic Pipeline

TalentLens began as a UiPath-only RPA proof of concept — folder-watching, keyword rules, Excel I/O. That POC demonstrated exactly why rule-based automation cannot screen resumes: keyword rules have no understanding of meaning, and reject any candidate whose vocabulary differs from the job description's. The project pivoted to the semantic NLP pipeline in this repository. The RPA/batch layer is not included here because it contained nothing intelligent by design — everything that makes TalentLens work lives in `src/`, and the Streamlit app (`app.py`) exercises the entire pipeline end to end.

## Known Limitations

- **Extraction generalization:** the line-based section extractor fails on non-standard resume layouts (discovered when a full-corpus test run produced zero scores on livecareer-formatted resumes). This is an extraction failure, not a semantic-matching failure — the fix is a more robust layout-aware extractor, not recalibrating to one corpus format, which would be overfitting.
- Embedding matching is English-only as configured.
- Scoring calibration anchors were tuned on a limited resume set; production use would require validation against recruiter-labeled data.

## Tech Stack

PyMuPDF · spaCy · sentence-transformers (`all-MiniLM-L6-v2`) · scikit-learn · SHAP · Streamlit · pandas/openpyxl

## Author

**Aryan Sinha** — B.Tech CSE (AIML), Manipal University Jaipur.
Developed during an internship at TSP Tech.

## License

MIT — see [LICENSE](LICENSE).
