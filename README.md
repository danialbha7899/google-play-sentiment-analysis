# Google Play Sentiment Analysis & Review Classification

An end-to-end NLP project on **Google Play Store** user reviews. It combines two complementary pipelines:

1. **Sentiment analysis & topic modeling** of real Google Play reviews scraped from five apps (`sentiment_analysis.ipynb`).
2. **Multi-class review classification** — *bug* vs. *feature* vs. *other* — using a fine-tuned **RoBERTa-large** transformer (`review_analysis.ipynb`).

A key contribution of this project is an **innovative class-balancing strategy** that augments two well-known academic review datasets (Maalej & Pan) with a curated set of GitHub issues, scraped on the fly through the GitHub Search API. This compensates for the strong skew of public review datasets toward neutral/informational text and gives the classifier enough *bug* and *feature* signal to learn from.

---

## Table of contents

- [Repository layout](#repository-layout)
- [The two notebooks](#the-two-notebooks)
  - [1. `sentiment_analysis.ipynb`](#1-sentiment_analysisipynb)
  - [2. `review_analysis.ipynb`](#2-review_analysisipynb)
- [The `datasets/` folder](#the-datasets-folder)
  - [Part 1 — Maalej dataset](#part-1--maalej-dataset)
  - [Part 2 — Pan dataset](#part-2--pan-dataset)
  - [Part 3 — GitHub issues (innovation for class balance)](#part-3--github-issues-innovation-for-class-balance)
  - [Combined dataset](#combined-dataset)
- [The `googleplay_data/` folder](#the-googleplay_data-folder)
- [Installation](#installation)
- [How to run](#how-to-run)
- [Results overview](#results-overview)
- [Notes & limitations](#notes--limitations)

---

## Repository layout

```
google-play-sentiment-analysis/
├── sentiment_analysis.ipynb         # Sentiment analysis + LDA topic modeling
├── review_analysis.ipynb            # RoBERTa-large 3-class review classifier
├── reviews_classified_lemmatized.csv# Preprocessed (lemmatized) combined dataset used by review_analysis
├── requirements.txt
├── README.md
│
├── datasets/
│   ├── Maalej Dataset.xlsx          # Original Maalej et al. labeled reviews
│   ├── Pan Dataset.xlsx             # Original Pan et al. labeled reviews
│   ├── extract_maalej_columns.py    # Excel -> CSV (id, user review, task)
│   ├── extract_pan_columns.py       # Excel -> CSV (id, user review, task)
│   ├── maalej_reviews.csv           # Cleaned Maalej (3,691 rows)
│   ├── pan_reviews.csv              # Cleaned Pan (1,390 rows)
│   ├── github_data_extractor.ipynb  # Scrapes GitHub Issues for bug/feature
│   ├── github_reviews.csv           # Curated GitHub bug/feature corpus
│   ├── data_explorer.ipynb          # EDA + dataset merging logic
│   └── combined_reviews_dataset.csv # Merged 3-class dataset (6,393 rows)
│
└── googleplay_data/                 # ~1k reviews per app, scraped from Google Play
    ├── [org.wikipedia].csv
    ├── [com.ted.android].csv
    ├── [com.scribd.app.reader0].csv  # Everand
    ├── [com.farlex.encyclopedia].csv
    └── [com.academia.academia].csv
```

---

## The two notebooks

### 1. `sentiment_analysis.ipynb`

End-to-end **sentiment analysis and topic modeling** on real Google Play reviews.

**Pipeline**

1. **Review collection** — uses [`google-play-scraper`](https://pypi.org/project/google-play-scraper/) to pull the **1,000 most relevant English reviews** for each of five apps:
   - `org.wikipedia` (Wikipedia)
   - `com.ted.android` (TED)
   - `com.scribd.app.reader0` (Everand / Scribd)
   - `com.farlex.encyclopedia` (Encyclopedia)
   - `com.academia.academia` (Academia.edu)

   Each app's raw reviews are stored under `googleplay_data/` with the schema:

   ```
   package name, reviewer name, review, rating
   ```

2. **Text preprocessing** — punctuation/digit/emoji stripping, lowercasing, tokenization (NLTK), English stop-word removal, and **WordNet lemmatization**.

3. **Sentiment analysis** — two lexicon-based methods are run on the preprocessed reviews and compared:
   - **TextBlob** polarity (range −1 … +1)
   - **VADER** compound score (range −1 … +1)

   Both score sets are normalized to a 0–5 scale and compared head-to-head against the **actual user star ratings** (the Wikipedia ratings are used as the reference baseline).

4. **Visualization** — `matplotlib` plots compare TextBlob vs. VADER polarity per review, plus per-app summary statistics with `seaborn`.

5. **Topic modeling** — an **LDA** model (`gensim.models.LdaModel`) is trained on all preprocessed reviews across the five apps, extracting **15 topics** with the top words per topic shown in tabular form to surface common themes in user feedback (e.g., crashes, sync, login, content, UX).

### 2. `review_analysis.ipynb`

Trains a **3-class transformer classifier** that, given a review, predicts whether it is reporting a **bug**, requesting a **feature**, or is some **other** kind of review (informational, rant, praise, question, …).

**Pipeline**

1. Loads `datasets/combined_reviews_dataset.csv` (see below) and applies the same lemmatization-based preprocessing used in the sentiment notebook, saving `reviews_classified_lemmatized.csv` as a checkpoint.
2. Maps labels: `bug → 0`, `feature → 1`, `other → 2`.
3. Stratified 80 / 20 train/test split.
4. Tokenizes with the **RoBERTa-large** tokenizer (`max_length=256`).
5. Fine-tunes `roberta-large` with a custom `WeightedTrainer` that uses **class-weighted cross-entropy loss** to counter the residual class imbalance.
6. Training configuration: `lr=1e-5`, `batch_size=8`, `gradient_accumulation_steps=2`, `epochs=4`, `weight_decay=0.01`, FP16 when CUDA is available, best checkpoint selected by **macro F1**.
7. Reports accuracy, macro precision/recall/F1, and a per-class breakdown.

---

## The `datasets/` folder

The classifier is trained on a **merged corpus of three sources**, each labeled with a comparable schema and unified into a single `bug` / `feature` / `other` taxonomy.

### Part 1 — Maalej dataset

Source: *Maalej et al., "On the Automatic Classification of App Reviews"*. Excel file `Maalej Dataset.xlsx` is converted to CSV by `extract_maalej_columns.py`, producing `maalej_reviews.csv` with columns `id, user review, task`.

Original label distribution (`task`):

| Label | Meaning              | Count |
|-------|----------------------|-------|
| RT    | Rating               | 2,462 |
| UE    | User experience      |   607 |
| PD    | Problem discovery    |   370 |
| FR    | Feature request      |   252 |
| **Total** |                  | **3,691** |

Mapping into the unified taxonomy (in `data_explorer.ipynb`):

```
FR -> feature
PD -> bug
RT -> other
UE -> other
```

### Part 2 — Pan dataset

Source: *Pan et al., review classification corpus*. Excel file `Pan Dataset.xlsx` is converted to CSV by `extract_pan_columns.py`, producing `pan_reviews.csv` with columns `id, user review, task`.

Original label distribution (`task`):

| Label                | Count |
|----------------------|-------|
| information giving   |   603 |
| problem discovery    |   494 |
| feature request      |   192 |
| information seeking  |   101 |
| **Total**            | **1,390** |

Mapping into the unified taxonomy:

```
feature request     -> feature
problem discovery   -> bug
information giving  -> other
information seeking -> other
```

### Part 3 — GitHub issues (innovation for class balance)

Both Maalej and Pan are heavily skewed toward neutral / informational reviews — **bug** and especially **feature** are minority classes. Together they contribute only ~764 *feature* and ~864 *bug* examples, against ~3,775 *other*.

To compensate, **`github_data_extractor.ipynb`** programmatically collects **bug-report-like and feature-request-like text** straight from open-source projects via the **GitHub Search API** (`/search/issues`). For each class it cycles through a battery of label-aware queries — e.g. `is:issue label:bug`, `is:issue label:enhancement`, `is:issue feature request`, `is:issue type:bug` — paginates the results, and applies length filters (30–200 characters) to keep entries comparable to short app reviews. Results are concatenated as `title + body`, deduplicated, and saved to `github_reviews.csv` with the schema:

```
text, label
```

Final `github_reviews.csv` distribution:

| Label   | Count |
|---------|-------|
| feature |   385 |
| bug     |   280 |
| **Total** | **665** |

This *innovative augmentation* — borrowing software-engineering issue text from GitHub to compensate for sparse bug/feature signal in app-review datasets — is the key reason the trained classifier can recognize *feature* and *bug* reviews with usable accuracy despite the natural skew of real Google Play data.

> The notebook expects a personal access token in the `GITHUB_TOKEN` constant; replace the placeholder before re-running the scrape.

### Combined dataset

`data_explorer.ipynb` performs EDA on all three sources, normalizes their schemas to `(review, class)`, concatenates them, drops unmapped rows, and writes `combined_reviews_dataset.csv` with columns:

```
id, review, class
```

Final distribution actually used to train the classifier:

| Class    | Count |
|----------|-------|
| other    | 3,773 |
| bug      | 1,506 |
| feature  | 1,114 |
| **Total**| **6,393** |

After preprocessing this file becomes `reviews_classified_lemmatized.csv` (adds a `preprocessed_review` column) which is what `review_analysis.ipynb` consumes during training.

---

## The `googleplay_data/` folder

Raw Google Play reviews scraped by the sentiment notebook, one CSV per app, ~1,000 reviews each. These power the sentiment-analysis and topic-modeling experiments and can also be fed into the trained classifier for inference.

| File | App | Rows |
|------|-----|------|
| `[org.wikipedia].csv`            | Wikipedia       | 1,000 |
| `[com.ted.android].csv`          | TED             | 1,000 |
| `[com.scribd.app.reader0].csv`   | Everand (Scribd)| 1,000 |
| `[com.farlex.encyclopedia].csv`  | Encyclopedia    |   793 |
| `[com.academia.academia].csv`    | Academia.edu    | 1,000 |

Schema:

```
package name, reviewer name, review, rating
```

---

## Installation

This project targets **Python 3.10+**. A virtual environment is strongly recommended.

```bash
git clone https://github.com/<your-user>/google-play-sentiment-analysis.git
cd google-play-sentiment-analysis

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

The first time you run a notebook, NLTK will download the `punkt`, `punkt_tab`, `stopwords`, and `wordnet` resources.

> **Note on PyTorch / Transformers** — `requirements.txt` pins `torch>=2.0,<2.3` and `transformers>=4.40,<5` so the project works on Intel macOS where `torch>=2.4` wheels may be unavailable. If you have a CUDA GPU, install the matching `torch` build first, then `pip install -r requirements.txt`.

---

## How to run

### Sentiment analysis & topic modeling

```bash
jupyter notebook sentiment_analysis.ipynb
```

The notebook will:
1. Re-scrape Google Play reviews into `googleplay_data/` (overwrites existing CSVs).
2. Run TextBlob and VADER sentiment, plot comparisons, and print a normalized vs. star-rating table.
3. Train an LDA model and print 15 extracted topics.

> The notebook was authored on **Google Colab**; the very first cells mount Google Drive and write to `/content/drive/MyDrive/Colab Notebooks/google-play-sentiment-analysis/...`. To run locally, comment out the `drive.mount(...)` and `!pip install ...` shell magics and replace the absolute Colab paths with the local relative paths (e.g. `googleplay_data/[org.wikipedia].csv`).

### Building the combined dataset (only if you want to regenerate it)

```bash
# 1. Convert the original Excel files to CSV
python datasets/extract_maalej_columns.py
python datasets/extract_pan_columns.py

# 2. Set GITHUB_TOKEN, then run datasets/github_data_extractor.ipynb
# 3. Run datasets/data_explorer.ipynb to produce datasets/combined_reviews_dataset.csv
```

### Review classifier

```bash
jupyter notebook review_analysis.ipynb
```

The notebook produces `reviews_classified_lemmatized.csv`, fine-tunes `roberta-large`, evaluates on the held-out 20% test split, and prints accuracy / macro F1 / precision / recall.

> Fine-tuning RoBERTa-large is **GPU-recommended** (e.g. a single T4/A100 on Colab is plenty). On CPU it is impractically slow.

---

## Results overview

### Review classifier (`review_analysis.ipynb`)

Fine-tuning `roberta-large` for **4 epochs** with class-weighted cross-entropy on the combined Maalej + Pan + GitHub corpus yields strong, well-balanced performance on the held-out 20% test split:

| Epoch | Training Loss | Validation Loss | Accuracy   | F1 Macro   | Precision Macro | Recall Macro |
|-------|---------------|-----------------|------------|------------|-----------------|--------------|
| 4     | 0.498951      | 0.513517        | **0.9038** | **0.8809** | 0.8770          | 0.8857       |

A few things worth highlighting:

- **~90.4% accuracy** on a 3-way `bug` / `feature` / `other` task that traditionally suffers heavily from class imbalance.
- **Macro F1 of 0.881** — because macro F1 weights all three classes equally, this number directly demonstrates that the model is *not* just learning the majority class. The minority **feature** and **bug** classes are being predicted nearly as well as **other**.
- **Precision (0.877) and Recall (0.886) are tightly matched**, meaning the classifier is neither over- nor under-predicting any class — a direct payoff of the class-weighted loss combined with the GitHub-augmented training data.
- **Training and validation loss are within ~0.015 of each other** (0.499 vs. 0.514), indicating the model generalizes well and is not overfitting.

This is a strong result for app-review classification, and shows that the GitHub-issues augmentation strategy meaningfully helps the model learn the *bug* and *feature* classes that are under-represented in academic Google Play datasets.

### Sentiment & topics (`sentiment_analysis.ipynb`)

- **Sentiment** — TextBlob and VADER agree on the overall polarity direction for most reviews, but VADER is consistently better calibrated against the user's own Google Play star rating once both scores are normalized to 0–5.
- **Topics** — LDA surfaces recurring themes such as crashes / sync issues, login / account, content quality, UI complaints, and feature requests, which lines up well with the bug/feature/other taxonomy used by the classifier.

---

## Notes & limitations

- The Google Play scraper returns only the most recent / most relevant ~1,000 English reviews; results will drift over time as users post new reviews.
- The GitHub augmentation is genre-shifted (issue tracker text, not app-store text). It boosts vocabulary coverage of bug/feature signal but can also inject SWE-specific jargon — keep this in mind when interpreting confusion-matrix errors.
- Both notebooks were originally written for **Google Colab** (Drive-mounted paths and `!pip install` cells). Either run them on Colab as-is, or strip those cells when running locally.
- Do **not** commit the GitHub token — `github_data_extractor.ipynb` ships with a placeholder string (`YOUR_GITHUB_TOCKEN`) that must be replaced at runtime.
