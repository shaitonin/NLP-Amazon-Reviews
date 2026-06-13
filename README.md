# NLP Pipeline on Amazon Product Reviews

A complete Natural Language Processing pipeline applied to 200,000 Amazon customer reviews across two contrasting product domains — **Beauty** and **Electronics**.

---

## Overview

This project builds an end-to-end NLP pipeline that covers:

- **Text cleaning** — HTML removal, contraction expansion, normalization
- **Preprocessing** — tokenization, stopword removal, stemming, lemmatization
- **Vector representation** — TF-IDF with bigrams, cosine similarity search, t-SNE visualization
- **Sentiment analysis** — VADER (lexical) + supervised classifiers (Naive Bayes, Logistic Regression)
- **Information extraction** — Named Entity Recognition (spaCy), regex patterns, Levenshtein normalization
- **Knowledge graph** — entity co-occurrence graph with community detection (NetworkX)

The two domains were chosen deliberately for their linguistic contrast: Beauty reviews use sensory and dermatological vocabulary; Electronics reviews use technical specifications and compatibility language. This makes classification harder and cross-domain comparison analytically richer.

---

## Results at a Glance

| Task | Method | Key metric |
|---|---|---|
| Sentiment classification | Logistic Regression (TF-IDF) | Accuracy **73.0%**, F1 macro **0.654** |
| Sentiment classification | Naive Bayes (TF-IDF) | Accuracy **69.7%**, F1 macro **0.585** |
| Lexical sentiment | VADER | Global agreement with star rating **54.5%** |
| Named entity extraction | spaCy `en_core_web_sm` | **24,630** entities across 10k reviews |
| Knowledge graph | NetworkX greedy modularity | **65 nodes**, **210 edges**, **5 communities** |

> The hardest problem is 3-star reviews: VADER classifies 74.9% of them as positive, and the best classifier reaches only F1 = 0.364 on that class — a real linguistic property of ambivalent evaluation, not a model deficiency.

---

## Dataset

**Source:** [Amazon US Customer Reviews Dataset](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset) (Kaggle)

| Category | Full dataset | Sample used |
|---|---:|---:|
| Beauty | 5,115,666 reviews | 100,000 |
| Electronics | 3,093,869 reviews | 100,000 |

The sample is **stratified by star rating** (20,000 reviews per star, per category) using reservoir sampling — balanced classes, reproducible with `seed=42`, peak memory ~400 MB.

> Data files are not included in this repository (each is ~700–900 MB). See [Reproducing the Results](#reproducing-the-results) for download instructions.

---

## Repository Structure

```
NLP-Amazon-Reviews/
├── Notebook.ipynb       # Full pipeline (runnable on Google Colab)
├── Report.md            # Detailed methodology and results
├── EDA.md               # Exploratory data analysis findings
├── eda_images/          # EDA plots
│   ├── 01_rating_distribution.png
│   ├── 02_word_count_distribution.png
│   ├── 03_wordcount_by_rating.png
│   ├── 04_reviews_by_year.png
│   ├── 05_helpful_ratio.png
│   ├── 06_top_words.png
│   └── 07_words_sentiment.png
└── .gitignore
```

---

## Pipeline Summary

### 1. Data Cleaning
- Remove HTML tags and entities (`html.unescape` + regex)
- Expand contractions before punctuation removal (`contractions` library) — preserves `not` as an explicit token
- Lowercase, strip punctuation (keep digits for technical specs like `16gb`, `4k`)

### 2. Preprocessing
- **Tokenization** — NLTK Punkt tokenizer
- **Stopwords** — NLTK English list + 12 domain-neutral words; `not`, `no`, `nor` explicitly kept
- **Stemming** — Porter Stemmer (for comparison)
- **Lemmatization** — WordNet + POS tagging (used as primary representation)

Lemmatization reduces vocabulary by 9.2% (90,227 → 81,926 types) while keeping valid English words. Stemming reduces 29.6% but produces unreadable forms (`realli`, `batteri`, `qualiti`).

### 3. Vector Representation
- **TF-IDF** — 30,000 features, unigrams + bigrams, `sublinear_tf=True`
- Matrix: 200,000 × 30,000, density 0.187%
- 74.7% of features are bigrams — captures expressions like *battery life*, *sound quality*, *not recommend*
- **Cosine similarity search** — domain-specific queries return 100% correct-domain results

### 4. Sentiment Analysis
- **VADER** works well for strongly positive reviews (4★: 89.2%, 5★: 93.1%) but fails for ambivalent ones (3★: 3.2% agreement)
- **Logistic Regression** beats Naive Bayes on all metrics, especially on the neutral class (F1 +62%)
- Both models confirm: 3-star reviews are genuinely hard — reviewers praise before complaining

### 5. NER & Knowledge Graph
- **spaCy** extracts ORG, PRODUCT, MONEY, CARDINAL, DATE entities
- **Regex** captures durability mentions (*"stopped working after 2 weeks"*), prices, storage specs, SPF values
- **Levenshtein normalization** merges 200 spelling variants (limitation: fails on short acronyms — `iPad`→`iPod`, `UPS`→`USB`)
- **Co-occurrence graph**: Amazon is the most central node (degree 0.672) — reviewers discuss purchase experience as much as the product itself

---

## Reproducing the Results

The notebook runs on **Google Colab** (free tier, ~400 MB RAM peak).

1. Create a free account at [kaggle.com](https://www.kaggle.com)
2. Go to `kaggle.com/settings > API > Create New Token` — download `kaggle.json`
3. Open `Notebook.ipynb` in Google Colab
4. In the data download cell, upload your `kaggle.json` when prompted — the notebook handles the rest

---

## Key Findings

- **Durability is the #1 review argument.** Duration mentions (1,480 in 10k reviews) outnumber price comparisons (1,316) and technical specs. "*Stopped working after 2 weeks*" is the most recurrent negative argument in both domains.
- **`not` is the most informative token.** After contraction expansion, `not` ranks #1 in TF-IDF weight in both Beauty and Electronics. Negation bigrams dominate the top-20 features.
- **Domains separate cleanly; sentiment does not.** t-SNE shows clear category clustering but no sentiment gradient — positive and negative reviews share most vocabulary, with differences in compositional patterns (negation, contrast) that linear models struggle to capture.
- **Amazon dominates the knowledge graph** as a transactional context entity, not a product entity — present in both domains with betweenness centrality 0.346.

---

## Dependencies

All dependencies are installed within the notebook. Main libraries:

| Library | Usage |
|---|---|
| `nltk` | Tokenization, stopwords, stemming, lemmatization, POS tagging |
| `scikit-learn` | TF-IDF, Naive Bayes, Logistic Regression, t-SNE, metrics |
| `spacy` (`en_core_web_sm`) | Named Entity Recognition |
| `vaderSentiment` | Lexical sentiment analysis |
| `networkx` | Knowledge graph construction and analysis |
| `contractions` | Contraction expansion |
| `matplotlib` / `wordcloud` | Visualization |

---

## Documentation

- [Report.md](Report.md) — full methodology, design decisions, and results for every pipeline section
- [EDA.md](EDA.md) — exploratory data analysis with statistics and visualizations
