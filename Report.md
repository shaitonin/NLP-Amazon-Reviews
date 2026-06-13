## 1. Introduction and Problem Definition

The growth of e-commerce has generated a massive volume of unstructured text in the form of consumer reviews. Each review contains opinions, preferences, complaints, and recommendations that, when analyzed at scale, offer significant value to both companies and NLP researchers.

This project develops a complete Natural Language Processing pipeline over Amazon product reviews, with two central objectives:

1. **Sentiment and category classification**: automatically determine the polarity of a review (positive, negative, neutral) and identify the product category it belongs to, based solely on the text.
2. **Knowledge extraction**: identify relevant named entities (brands, ingredients, technical specifications), model latent topics, and build a knowledge graph that relates entities and concepts present in the corpus.

The choice of two contrasting categories — **Beauty** and **Electronics** — is deliberate: the two domains differ in vocabulary, the type of named entities, review length, and sentiment distribution, making the classification problem richer and the cross-domain comparison analytically relevant.

---

## 2. Corpus

### 2.1 Description and Origin

The corpus used is the **Amazon US Customer Reviews Dataset**, publicly available on the Kaggle platform:

> **Source:** [kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset/data)  
> **License:** Available for academic and research use.

The dataset is a collection of customer reviews from Amazon.com in the United States, covering dozens of product categories. Each entry corresponds to an individual review and includes the review text, a numeric rating from 1 to 5 stars, product metadata, and information about the review's helpfulness.

For this project, two categories were selected:

| Category | File | Size | Reviews (full dataset) |
|---|---|---|---|
| Beauty | `amazon_reviews_us_Beauty_v1_00.tsv` | ≈ 2 GB | 5,115,666 |
| Electronics | `amazon_reviews_us_Electronics_v1_00.tsv` | ≈ 1.7 GB | 3,093,869 |

For computational feasibility reasons, **100,000 reviews per category** were selected (20,000 per star rating), using **stratified sampling by `star_rating`** with reservoir sampling.

#### Validation criteria

Before entering the sample, each row passes through three filters applied during reading:

- Minimum length of **200 characters** after HTML tag removal — ensures sufficient text for linguistic analysis
- `star_rating` between **1 and 5** — excludes corrupted or malformed records
- Presence of **at least one alphabetic character** — excludes rows composed only of numbers, symbols, or markup

The number of valid rows per class, verified over the full dataset, was:

| Stars | Beauty | Electronics |
|:---:|---:|---:|
| 1★ | 203,521 | 193,202 |
| 2★ | 122,378 | 112,095 |
| 3★ | 173,583 | 139,408 |
| 4★ | 320,138 | 293,246 |
| 5★ | 1,145,553 | 743,093 |

All classes have volume far exceeding the 20,000 samples required, making stratification feasible without compromising randomness.

#### Sampling strategy

Stratified sampling was implemented with **independent reservoir sampling per class** (Algorithm R), in a single pass over the file — the full dataset is never loaded into memory. For each valid row processed, it enters its class reservoir with decreasing probability, ensuring that at the end each of the 20,000 positions is occupied by a row chosen uniformly from all valid rows in that class. Reproducibility is guaranteed by a fixed seed (`random.Random(42)`) isolated from the rest of the notebook.

The result is a **balanced, random, and reproducible** sample, with peak memory usage of approximately 400 MB — suitable for execution on free Colab.

**Why balance rather than sample proportionally?** The original dataset has about 55–60% of reviews with 5 stars. Sampling in the same proportion would cause classifiers to learn to almost always predict the majority class, inflating accuracy but hiding real performance on classes with fewer examples (1 to 3 stars). With 20,000 reviews per star, each class contributes equally to training and per-class evaluation (precision, recall, F1) reflects the model's real performance.

### 2.2 Justification of Choice

Consumer reviews are one of the most studied linguistic phenomena in applied NLP. Unlike journalistic or academic corpora, reviews capture spontaneous, subjective, and opinion-oriented language — precisely the type of text where techniques such as sentiment analysis, topic modeling, and NER demonstrate the greatest practical utility and greatest technical challenge.

The choice of the Amazon US Customer Reviews is based on four objective arguments:

**Natural supervision without annotation cost.** The `star_rating` column functions as a quantitative proxy of the sentiment expressed in the text, obtained directly from real user behavior. This allows training and evaluating supervised classifiers without resorting to manual annotation, whose cost and subjectivity would introduce additional bias.

**Scale and statistical representativeness.** With more than 8 million reviews in the two selected categories alone, the dataset offers sufficient volume for samples of 100,000 documents per category to be statistically representative of the real opinion distribution, without risk of overfitting to the peculiarities of a small subset.

**Linguistic contrast between domains.** Beauty and Electronics belong to domains with distinct specialized vocabularies, different rhetorical patterns, and contrasting types of named entities: Beauty operates with ingredients, textures, and dermatological effects; Electronics with technical specifications, models, and hardware compatibilities. This contrast makes the pipeline more challenging and the results more informative than if the two domains were linguistically close.

**Established use in the literature.** The Amazon Customer Reviews dataset is a reference in large-scale sentiment analysis studies. Its use allows the results obtained in this project to be contextualized and compared with existing benchmarks.

### 2.3 Dataset Structure

Each row of the dataset corresponds to a review and contains the following columns used in this project:

| Column | Type | Description |
|---|---|---|
| `review_id` | string | Unique review identifier |
| `product_id` | string | Product identifier |
| `product_title` | string | Product name |
| `product_category` | string | Category (Beauty / Electronics) |
| `star_rating` | int (1–5) | Rating given by the customer |
| `helpful_votes` | int | Number of "helpful" votes |
| `total_votes` | int | Total votes received |
| `verified_purchase` | Y/N | Indicates whether the purchase was verified |
| `review_headline` | string | Review title |
| `review_body` | string | Full review text *(target variable for NLP)* |
| `review_date` | date | Publication date |

### 2.4 Exploratory Analysis of the Sample

The exploratory analysis was conducted on the final sample of 200,000 reviews. The main findings are documented in detail in the `EDA.md` file; the most relevant points for the pipeline are summarized below.

**Data quality.** The corpus has no duplicates (`review_id` unique in 100% of records) and null values are negligible — only 1 occurrence in `product_title` and 5 in `review_headline`. The central columns for NLP (`review_body`, `star_rating`, `product_category`) are complete.

**Review length.** Electronics produces considerably longer reviews: median of 84 words compared to 71 in Beauty, with a maximum tail of 7,740 vs. 4,098 words. In both categories the distribution is right-skewed — the median is more representative of typical length than the mean. Length varies little across rating classes, although 2- and 3-star reviews in Electronics are slightly longer, possibly because mixed opinions require more text to be justified.

**Temporal distribution.** Reviews cover the period from July 1999 to August 2015, with about 65% of the sample concentrated in the years 2012–2015. Data prior to 2007 represents less than 5% of the corpus. This means that the vocabulary and products reflected in the corpus are predominantly from the first half of the 2010s.

**Verified purchases.** Approximately 73% of reviews correspond to purchases verified by Amazon (72.4% in Beauty and 73.6% in Electronics), indicating a high degree of review credibility.

**Review helpfulness.** About 61% of reviews received at least one "helpful" vote. 1-star reviews have the highest average helpful ratio (0.51 in Beauty and 0.44 in Electronics), suggesting that readers find negative reviews more useful for purchase decision-making.

**Vocabulary by domain.** Term frequency analysis reveals clearly distinct vocabularies: Beauty focuses on attributes such as *hair*, *skin*, and *product*, while Electronics revolves around *sound*, *quality*, and *headphones*. Generic words such as *use*, *like*, and *get* appear in both categories, reinforcing the need for techniques like TF-IDF to identify the truly discriminative terms of each domain.

### 2.5 Reproduction Instructions

To reproduce the results of this project:

1. Create a free account at [kaggle.com](https://www.kaggle.com)
2. Go to `kaggle.com/settings > API > Create New Token` to obtain the `kaggle.json` file
3. Run the `Notebook.ipynb` notebook in Google Colab — in the download cell, upload the `kaggle.json` when prompted

---

## 3. Data Cleaning

Before any linguistic transformation, the raw text passes through a cleaning step that removes noise introduced by the Amazon web interface and normalizes the text format. The result is stored in the `review_clean` column, keeping the original `review_body` column intact for reference.

Cleaning is applied to each review individually through a sequential function with five steps:

### 3.1 HTML and URL Removal

The `review_body` field comes directly from the Amazon web interface, where users wrote their reviews in a rich text editor. This introduces two types of noise:

- **HTML tags** — elements such as `<br />` (line break) that the browser rendered visually but which, in plain text, appear as characters with no linguistic meaning. Removal is done with regex `<[^>]+>`, which eliminates any sequence between `<` and `>`.
- **HTML entities** — sequences such as `&amp;` (`&`), `&lt;` (`<`), and `&#34;` (`"`) that represent special characters in HTML. They are converted to the actual character before tag removal, via `html.unescape()`.
- **URLs** — web addresses occasionally included in reviews carry no semantic content relevant for sentiment analysis or classification, and are removed with the pattern `https?://\S+|www\.\S+`.

### 3.2 Contraction Expansion

Before punctuation removal, verbal contractions are expanded to their full forms using the `contractions` library. This step is applied while the apostrophe is still present in the text — expanding after removing punctuation would be ineffective because the contracted form would already have been destroyed.

| Contraction | Expanded form |
|---|---|
| `don't` | `do not` |
| `doesn't` | `does not` |
| `won't` | `will not` |
| `wouldn't` | `would not` |
| `can't` | `cannot` |
| `it's` | `it is` |

The expansion preserves negation markers (`not`) as explicit tokens, which is critical for two later modules: **VADER** (whose sentiment inversion logic depends on recognizing `not` in context) and **supervised classifiers** (which then distinguish features like `not work` and `not recommend` from their affirmative forms).

**Limitation:** the `contractions` library only expands verbal contractions. Possessives like `wife's` or `product's` are not contractions — the apostrophe is a genitive marker, not an elision — and are correctly preserved until the punctuation removal step, where the apostrophe is then eliminated (`wife's` → `wife s`). This loss is acceptable because the genitive does not alter sentence polarity.

### 3.3 Lowercasing

All text is converted to lowercase after contraction expansion. The order is relevant: the `contractions` library works better on text with original capitalization (`I'm`, `Don't`) than on already-lowercased text.

### 3.4 Punctuation and Special Character Removal

A filter is applied that retains only letters (`a–z`), digits (`0–9`), and spaces, replacing any other character with a space. Since contractions were already expanded in step 3.2, this step eliminates residual punctuation without destroying negations.

The decision to keep digits is deliberate: in Electronics, sequences like `4k`, `16gb`, or `usb 30` preserve technical information relevant for category classification and entity extraction in Section 6.

### 3.5 Extra Whitespace and Line Break Removal

Previous steps may leave multiple consecutive spaces where punctuation or tags were. A final step collapses any sequence of whitespace into a single space and removes leading and trailing spaces.

### 3.6 Result

The example below uses a real review with multiple verbal contractions, showing the full effect of the pipeline:

**Before:**
```
This boombox played one time, and then wouldn't work at all afterwards.
We tried multiple CDs and they spin, but don't play. Really disappointed
the 4 and 6 year old kids who it was a gift for. Find another boombox if
you want one that actually plays music.
```

**After:**
```
this boombox played one time and then would not work at all afterwards
we tried multiple cds and they spin but do not play really disappointed
the 4 and 6 year old kids who it was a gift for find another boombox if
you want one that actually plays music
```

The contractions `wouldn't` and `don't` were expanded to `would not` and `do not` — preserving negation markers as explicit tokens. Residual punctuation (`,`, `.`) was removed and the text normalized to lowercase. The resulting corpus is in uniform format and ready for tokenization.

---

## 4. Text Preprocessing

With clean text available in the `review_clean` column, Section 3 of the notebook applies the linguistic transformations that convert text into units processable by the models. The pipeline follows the canonical order: tokenization → stopword removal → morphological normalization (stemming or lemmatization) → POS tagging.

### 4.1 Tokenization

Tokenization divides each text string into a list of tokens using `nltk.word_tokenize`, which implements the Punkt tokenizer trained for English. Since contractions were already expanded in the cleaning step (`"don't"` → `"do not"` before reaching here), the tokenizer receives apostrophe-free text and produces clean tokens. Splitting by space would be insufficient for cases like punctuation adjacent to words (`"great!"` → `["great", "!"]`), which Punkt resolves correctly.

The result is stored in the `tokens` column. The length distribution by category after tokenization, measured over all 200,000 reviews:

| Category | Mean (tokens) | Std. dev. | Median | P75 | Maximum | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| Beauty | 98.3 | 86.5 | 73 | 112 | 4,138 | 12 |
| Electronics | 128.9 | 148.8 | 86 | 145 | 7,443 | 5 |
| **Global** | **113.6** | — | **78** | — | **7,443** | **5** |

Electronics produces reviews with 18% more tokens by median (86 vs 73), consistent with the pattern observed in the EDA. The standard deviation of Electronics (148.8) is almost double that of Beauty (86.5), indicating greater variability in length — there is a tail of very long technical reviews that has no equivalent in Beauty. The difference between mean and median in both categories confirms the right-skewed distribution: the tail of long reviews (max. 7,443 tokens) pulls the mean up, making the median the more representative indicator of typical length.

### 4.2 Stopword Removal

The stopword list combines two sources:

- **NLTK `stopwords.words("english")`** — 179 function words of the language (articles, prepositions, pronouns, auxiliaries)
- **Domain stopwords** — 12 words identified by frequency analysis: terms with a Beauty/Electronics occurrence ratio between 0.7 and 1.3 and high absolute frequency, with no discriminative power between categories

The final list of domain stopwords is: `get`, `first`, `still`, `two`, `one`, `way`, `since`, `thing`, `though`, `see`, `every`, `many`.

The selection applied two cumulative criteria measured on the real corpus: Beauty/Electronics ratio between 0.7 and 1.3 (neutrality between categories) **and** 1★/5★ ratio between 0.7 and 1.3 (sentiment neutrality). Words that passed the first criterion but failed the second were excluded — `never`, `would`, `however`, `could`, and `said` appear significantly more in negative reviews; `always`, `need`, and `also` appear more in positive ones.

Additionally, `not`, `no`, and `nor` were **removed from the standard NLTK list** (`STOP_WORDS -= {"not", "no", "nor"}`). These three words are in NLTK for historical reasons related to information retrieval, but have strong sentiment signal (1★/5★ ratio of 1.68, 1.36, and 2.08 respectively). With contraction expansion already implemented, `not` becomes especially relevant — "do not work", "do not recommend" are discriminative features.


### 4.3 Stemming — Porter Stemmer

Stemming applies a set of morphological rules to reduce each token to its root. The Porter algorithm, implemented in `nltk.stem.PorterStemmer`, is the most widely used for English and operates in five suffix replacement phases.

Transformation examples:

| Original | Stem |
|---|---|
| running | run |
| studies | studi |
| happily | happili |
| batteries | batteri |
| broken | broken |

Stemming produces forms that may not be valid dictionary words (`studi`, `happili`). This is acceptable for tasks where the objective is to reduce vocabulary and group morphological variations, but it hurts feature interpretability and word cloud quality.

The result is stored in the `tokens_stemmed` (list) and `text_stemmed` (string) columns.

### 4.4 Lemmatization — WordNetLemmatizer with POS Tagging

Lemmatization reduces each token to its canonical dictionary form (the *lemma*). Unlike stemming, the result is always a valid word. For the NLTK `WordNetLemmatizer` to correctly resolve ambiguities (e.g., "leaves" can be a noun or verb), each token is first tagged with `nltk.pos_tag` (Penn Treebank tagset) and the POS tag is converted to WordNet format before calling the lemmatizer.

| Original | Stem (Porter) | Lemma (WordNet) |
|---|---|---|
| running | run | run |
| better | better | good |
| studies | studi | study |
| happily | happili | happily |
| batteries | batteri | battery |
| leaves | leav | leaf *(NOUN)* / leave *(VERB)* |
| broken | broken | break |

The gain of lemmatization over stemming is evident in cases where the stemmer produces unrecognizable forms (`studi`, `batteri`, `leav`) — lemmatization preserves real words, which is critical for interpretable visualizations and for models that depend on embeddings or external lexicons.

The result is stored in the `tokens_lemmatized` (list) and `text_lemmatized` (string) columns.

### 4.5 Impact on Vocabulary

Morphological normalization reduces vocabulary size by unifying variations of the same semantic root. The values below were measured over all 200,000 reviews:

| Representation | Vocabulary | Reduction vs. raw |
|---|---:|---:|
| Raw tokens (without stopwords) | 90,227 | — |
| After stemming (Porter) | 63,563 | **29.6%** |
| After lemmatization (WordNet) | 81,926 | **9.2%** |

Stemming reduces vocabulary 3.2× more than lemmatization. This difference reflects each algorithm's strategy: the Porter Stemmer collapses forms that lemmatization keeps separate because they are distinct lemmas — for example, `"abbreviated"` and `"abbreviations"` are both reduced to the stem `"abbrevi"`, but their lemmas are `"abbreviate"` and `"abbreviation"` (distinct forms with different meanings).

Vocabulary reduction has a direct impact on the quality of vector representations: a smaller vocabulary produces less sparse TF-IDF matrices, which tends to benefit classifiers. However, as discussed in section 4.6, the loss of interpretability from stemming is a relevant cost in this project.

### 4.6 Design Decision: which normalization to use in subsequent sections

The `text_lemmatized` column is used as the primary input in subsequent sections. The table shows examples of real transformations of frequent corpus words that produce invalid forms in the stemmer:

| Original word | Stem (Porter) | Lemma (WordNet) |
|---|---|---|
| really | realli | really |
| quality | qualiti | quality |
| little | littl | little |
| headphones | headphon | headphones |
| tried | tri | tried |
| cable | cabl | cable |
| easy | easi | easy |
| pretty | pretti | pretty |
| battery | batteri | battery |

The stemmer produces non-existent forms — `realli`, `qualiti`, `littl`, `headphon`, `cabl`, `easi`, `pretti`, `batteri` — for high-frequency corpus words. Lemmatization preserves original forms in all cases.

Two concrete gains from lemmatization measured in the corpus:

**Real semantic grouping.** `bought`, `buying`, and `buys` converge to `buy`, concentrating the purchase intent signal in a single feature rather than distributed across three variants.

**Sufficient vocabulary reduction.** Lemmatization reduces vocabulary by 9.2% (from 90,227 to 81,926 unique types). Stemming reduces by 29.6% (to 63,563), but the difference has no practical impact — TF-IDF with `max_features=30,000` already limits vocabulary by frequency threshold, making the difference of 18,000 types between the two methods irrelevant.

Stemming is kept in the notebook exclusively for comparative demonstration.

---

## 5. Vector Representation and Text Search

### 5.1 Choice of Techniques

The corpus characteristics directly guide the choice of representations:

- **Specialized domain text with compound vocabulary** — product reviews use expressions like *battery life*, *hair conditioner*, and *sound quality* that lose meaning when fragmented into unigrams. Bigrams are essential.
- **Two lexically distinct domains** — the contrast between Beauty and Electronics makes TF-IDF especially effective: it weights rare and discriminative terms of each domain highly and generic shared terms low.

Two techniques were applied:

| Technique | Configuration |
|---|---|
| **TF-IDF with bigrams** | 30k features, ngram\_range=(1,2), sublinear\_tf |
| **t-SNE** | LSA 100 dims as preprocessing, perplexity=40 |

Similarity search (cosine) operates directly on TF-IDF vectors.

### 5.2 TF-IDF with Bigrams

The vectorizer was configured with `max_features=30,000`, `min_df=5`, `max_df=0.95`, and `sublinear_tf=True`. Real results over all 200,000 reviews:

| Metric | Value |
|---|---|
| Matrix dimensions | 200,000 × 30,000 |
| Density | 0.1870% |
| Bigrams in vocabulary | 22,401 (74.7% of features) |

Low density is expected in TF-IDF over natural language — most of the 30,000 terms do not appear in a given review. The high proportion of bigrams (74.7%) reflects the richness of compound expressions in the product review domain.

The **15 terms with highest mean TF-IDF weight** per category, measured over the full corpus:

| Rank | Beauty | Electronics |
|:---:|---|---|
| 1 | not | not |
| 2 | product | sound |
| 3 | use | work |
| 4 | hair | use |
| 5 | like | good |
| 6 | skin | would |
| 7 | would | headphone |
| 8 | smell | buy |
| 9 | make | great |
| 10 | work | quality |
| 11 | look | cable |
| 12 | well | well |
| 13 | good | speaker |
| 14 | really | ear |
| 15 | buy | like |

**Highlight: `not` leads in both categories** with the highest mean TF-IDF weight — a direct result of the decision to preserve negations as explicit tokens in the cleaning step (contraction expansion + removal of `not` from the stopword list). The negation signal is present and active in the vector representations.

Domain separation is evident in the following terms: *hair*, *skin*, and *smell* are exclusive to Beauty; *sound*, *headphone*, *cable*, *speaker*, and *ear* are exclusive to Electronics. Shared terms (*use*, *work*, *good*, *well*, *buy*) have similar weights in both categories — exactly the expected behavior of TF-IDF, which penalizes ubiquitous terms.

The **20 bigrams with highest mean TF-IDF weight** per category reveal even more specific language patterns:

| Rank | Beauty | Electronics |
|:---:|---|---|
| 1 | use product | sound quality |
| 2 | would not | not work |
| 3 | work well | would not |
| 4 | product not | work great |
| 5 | not use | work well |
| 6 | not work | could not |
| 7 | not like | work fine |
| 8 | not buy | not buy |
| 9 | smell like | stop work |
| 10 | look like | sound good |
| 11 | not sure | sound great |
| 12 | not know | not even |
| 13 | hair not | ear bud |
| 14 | could not | good sound |
| 15 | not even | not use |
| 16 | feel like | great sound |
| 17 | waste money | not know |
| 18 | not recommend | not recommend |
| 19 | not really | hdmi cable |
| 20 | sensitive skin | listen music |

Negation bigrams (`would not`, `not work`, `not buy`, `could not`, `not recommend`) dominate the top-20 in both categories, confirming that preserving `not` as a token is fundamental for capturing the discourse of dissatisfaction. In Beauty, sensory bigrams appear (`smell like`, `feel like`, `look like`) and domain bigrams (`sensitive skin`, `hair not`); in Electronics, performance evaluation bigrams predominate (`sound quality`, `work great`, `work fine`) and specification bigrams (`ear bud`, `hdmi cable`, `listen music`).

### 5.3 Similarity Search

The query passes through the same preprocessing pipeline as the corpus (cleaning → tokenization → stopword removal → lemmatization with POS tagging) and is transformed by the trained TF-IDF. **Cosine similarity** is calculated between the query vector and all corpus vectors.

**Real results from 3 queries (most relevant result from each):**

**Query 1 — *"battery life dies quickly"***

| Score | Category | Rating |
|---|---|:---:|
| 0.3886 | Electronics | 2★ |

> *"The battery box is heavy and annoying. The batteries die very quickly for the bass boost. The sound is clean but the…"*

Electronics result with direct mention of "batteries die very quickly" — the query was mapped precisely to the battery problem context. Scores for this query (0.32–0.39) are moderate because *battery* is discriminative of Electronics.

**Query 2 — *"moisturizing conditioner dry damaged frizzy hair"***

| Score | Category | Rating |
|---|---|:---:|
| 0.3677 | Beauty | 3★ |

> *"I didn't really notice a big difference in my hair. I have a very frizzy hair so I was expecting more. The brush is…"*

Beauty result with highly specific domain vocabulary — all 5 returned results were from Beauty, with none from Electronics. The 3★ rating illustrates the pattern already observed in sentiment analysis: the query describes a problem (frizzy and damaged hair) that appears in both positive reviews (product solved it) and negative ones (product didn't help). The system correctly retrieves by topic, not by sentiment.

**Query 3 — *"stopped working waste of money"***

| Score | Category | Rating |
|---|---|:---:|
| 0.4344 | Electronics | 1★ |

> *"This Product sounds really great and at the beginning played fairly well. I was really impressed with its quality. But…"*

Scores for this query are the highest of the three (0.38–0.43) because the generic complaint vocabulary (*stopped working*, *waste of money*) is very frequent in negative reviews from both categories. The mixed result between Electronics and Beauty in the top-5 is the expected behavior: the query contains no domain-specific terms.

### 5.4 t-SNE Visualization

t-SNE reduces TF-IDF vectors from 30,000 dimensions to 2D. Since t-SNE is infeasible directly in 30,000 dimensions, **TruncatedSVD with 100 components** is applied first as preprocessing. Applied over a stratified sample of **5,000 reviews** (500 per star per category).

**By category:** the separation between Beauty and Electronics is clearly visible. Beauty concentrates in the upper-left region and Electronics in the lower-right, with an overlap zone in the center where the shared generic vocabulary (*work*, *good*, *buy*) causes the two domains to converge. Isolated subclusters also emerge — a small cluster at the top and another at the lower-right — which likely correspond to reviews with very niche-specific vocabulary.

**By sentiment:** unlike the category separation, the 2D space does not show a visible sentiment gradient. 1★ and 5★ reviews are distributed in an interleaved fashion throughout the cloud, with no clear spatial separation. This result directly confirms what the classifiers found in Section 6: the TF-IDF space separates domains easily but does not separate sentiment linearly — the language of positive and negative reviews shares much vocabulary, and the differences are in compositional patterns (negation, contrast) that the 2D projection cannot capture.

---

## 6. Sentiment Analysis and Classification

### 6.1 VADER: Lexical Sentiment Analysis

VADER was applied to the `review_clean` column (expanded contractions, preserved negation markers) to obtain a **compound score** between −1 and +1 for all 200,000 reviews.

#### Mean score by star_rating

| Star Rating | Mean compound |
|:---:|---:|
| 1★ | −0.028 |
| 2★ | 0.193 |
| 3★ | 0.427 |
| 4★ | 0.671 |
| 5★ | 0.754 |

The progression is monotonic, confirming that VADER captures the general sentiment trend. However, the absolute values reveal two important problems.

**Problem 1 — 1★ reviews almost neutral for VADER.** The mean score of −0.028 for 1-star reviews is close to zero, indicating that VADER does not recognize the dissatisfaction expressed in these reviews. This occurs because negative reviewers frequently describe product qualities before exposing the problem ("*great sound quality, but stopped working after a week*") — the positive lexicon in the introduction compensates for the negative lexicon in the complaint.

**Problem 2 — 2★ reviews with positive score.** A mean compound of 0.193 for 2-star reviews, which on Amazon's scale represent dissatisfaction, reinforces the pattern above. The language of moderately negative reviews is frequently ambiguous.

#### VADER vs star_rating agreement

Using VADER's standard thresholds (compound ≥ 0.05 → positive; ≤ −0.05 → negative; otherwise → neutral) and grouping ratings into three expected polarities (1–2★ = negative, 3★ = neutral, 4–5★ = positive):

| Star Rating | Agreement with VADER |
|:---:|---:|
| 1★ | 50.5% |
| 2★ | 36.5% |
| 3★ | **3.2%** |
| 4★ | 89.2% |
| 5★ | 93.1% |
| **Global** | **54.5%** |

The global agreement of **54.5%** demonstrates that VADER, applied directly to reviews without adaptation, does not replace the `star_rating` label as a sentiment indicator — it only correlates with it.

The most relevant result is that of the **3★ class, with only 3.2% agreement**. The distribution of VADER polarities in 3-star reviews shows:

| VADER Polarity | % of 3★ reviews |
|---|---:|
| Positive | 74.9% |
| Negative | 21.9% |
| Neutral | **3.2%** |

The agreement heatmap confirms this pattern across all classes: of negative reviews (1–2★), 52.4% are classified as positive by VADER; of neutral reviews (3★), 74.9% are classified as positive; only positive reviews (4–5★) have high agreement with VADER (91.2%). VADER gets it right when sentiment is strong and positive, but fails systematically at distinguishing dissatisfaction from ambivalence.

In other words, VADER classifies **74.9% of mixed-opinion reviews as positive**. This finding has a direct linguistic explanation: 3-star reviews tend to acknowledge product qualities ("*good build quality*", "*nice design*") before pointing out limitations, and VADER, being a lexical method without global context, is dominated by the praise vocabulary in the first part of the review.

The extreme classes (4★ and 5★) show high agreement (89.2% and 93.1%), confirming that VADER is effective at identifying strongly positive sentiment, but inadequate as a sole classification method when the objective is to distinguish the intermediate classes.

---

### 6.2 Supervised Classification

Ratings were grouped into three classes for classifier training:

| Class | Ratings included | Justification |
|---|---|---|
| `negative` | 1★, 2★ | Explicit dissatisfaction |
| `neutral` | 3★ | Mixed, ambivalent opinion |
| `positive` | 4★, 5★ | Expressed satisfaction |

**Features:** TF-IDF vectors with bigrams (30,000 features, `sublinear_tf=True`), calculated over lemmatized tokens.  
**Split:** 80% train (160,000 reviews) / 20% test (40,000 reviews), stratified by class.  
**Test distribution:** 16,000 negative · 8,000 neutral · 16,000 positive.

**Note on balancing:** the original sample was stratified with 20,000 reviews per star, producing balanced classes (40% negative, 20% neutral, 40% positive) rather than the real dataset distribution (~75% positive). This is a deliberate choice: with natural distribution, a model that always predicted "positive" would achieve 75% accuracy without learning anything useful. Balancing forces the model to learn discriminative features for each class and makes per-class metrics comparable among themselves.

#### Naive Bayes (alpha=0.1)

| Class | Precision | Recall | F1-score | Support |
|---|:---:|:---:|:---:|---:|
| negative | 0.709 | 0.815 | 0.759 | 16,000 |
| neutral | 0.510 | 0.143 | 0.224 | 8,000 |
| positive | 0.707 | 0.855 | 0.774 | 16,000 |
| **macro avg** | **0.642** | **0.605** | **0.585** | 40,000 |
| **weighted avg** | **0.668** | **0.697** | **0.658** | 40,000 |
| **accuracy** | | | **0.697** | 40,000 |

#### Logistic Regression (C=1.0)

| Class | Precision | Recall | F1-score | Support |
|---|:---:|:---:|:---:|---:|
| negative | 0.750 | 0.831 | 0.788 | 16,000 |
| neutral | 0.490 | 0.289 | 0.364 | 8,000 |
| positive | 0.775 | 0.851 | 0.811 | 16,000 |
| **macro avg** | **0.672** | **0.657** | **0.654** | 40,000 |
| **weighted avg** | **0.708** | **0.730** | **0.713** | 40,000 |
| **accuracy** | | | **0.730** | 40,000 |

#### Model comparison

| Model | Accuracy | F1 macro | F1 weighted | Prec. macro | Recall macro |
|---|:---:|:---:|:---:|:---:|:---:|
| Naive Bayes | 0.697 | 0.585 | 0.658 | 0.642 | 0.605 |
| Logistic Regression | **0.730** | **0.654** | **0.713** | **0.672** | **0.657** |

**Logistic Regression outperforms Naive Bayes** on all metrics. The difference is most pronounced for the `neutral` class: F1 of 0.364 vs 0.224 — a 62% gain in F1 for the hardest class.

#### Analysis of results

**The bottleneck is the `neutral` class in both models.** The F1 of 0.364 (LR) and 0.224 (NB) for the `neutral` class contrasts sharply with the 0.76–0.81 values for `negative` and `positive` classes. The confusion matrices show that Naive Bayes misclassified 3,417 of the 8,000 neutral reviews as positive and 3,437 as negative, leaving only 1,146 correct (14.3% recall). Logistic Regression improves to 2,311 correct (28.9% recall), but the main error persists: 2,532 neutral reviews classified as positive and 3,157 as negative — the model still cannot capture the linguistic ambivalence of 3★ reviews.

**Naive Bayes fails more on `neutral` class recall (0.143)**, classifying 3★ reviews almost equally between negative (3,437) and positive (3,417). This reflects the model's conditional independence assumption, which cannot capture the compositional structure of sentences like "*good quality, but I don't recommend it*".

**Logistic Regression is better calibrated:** it improves `neutral` recall to 0.289 and reduces errors in the extreme classes — only 1,273 positive reviews classified as negative (vs. 1,906 in NB) and 1,417 negative reviews classified as positive (vs. 2,263 in NB). L2 penalization and the ability to learn negative weights for features allow capturing negation and contrast patterns that Naive Bayes ignores.

**Coherence between VADER and classifiers.** The macro F1 of 0.654 from Logistic Regression, combined with VADER's agreement of only 54.5%, confirms that the ambiguity of 3★ reviews is a real linguistic property of the corpus — and not a limitation of the individual models.

---

## 7. NER, Information Extraction, and Knowledge Graph

### 7.1 NER with spaCy

The `en_core_web_sm` model was applied over a stratified sample of **10,000 reviews** (1,000 per star per category) in a single pass, with the `tagger`, `parser`, and `lemmatizer` components disabled for efficiency. Five entity types were monitored: **ORG**, **PRODUCT**, **MONEY**, **CARDINAL**, and **DATE**.

#### Volume and distribution of extracted entities

| Type | Entities extracted |
|---|---:|
| ORG | 9,680 |
| CARDINAL | 6,361 |
| DATE | 6,189 |
| MONEY | 1,813 |
| PRODUCT | 587 |
| **Total** | **24,630** |

The **ORG** type is the most frequent — expected, as reviewers cite manufacturers and retailers to contextualize price and quality comparisons. **CARDINAL** surpasses **DATE** in volume, reflecting that reviews use numerical quantities intensively (stars, months, values). The **PRODUCT** type is the least frequent: the `sm` model was trained predominantly on journalistic text and has lower coverage of informal product names used in reviews.

#### Most mentioned brands by category

| Rank | Beauty | Electronics |
|:---:|---|---|
| 1 | amazon | amazon |
| 2 | gillette | sony |
| 3 | panasonic | ipod |
| 4 | braun | usb |
| 5 | asin | apple |
| 6 | conair | rca |
| 7 | lot | ipad |
| 8 | revlon | asin |
| 9 | mac | sennheiser |
| 10 | never | iphone |
| 11 | clarisonic | samsung |
| 12 | l'oreal | logitech |

**Amazon leads in both categories** with a significant margin — reviewers cite the retailer when comparing prices, mentioning the purchase process, or referencing third-party sellers. In Beauty, brands reflect the grooming and personal care segment (Gillette, Braun for shavers; Conair, Revlon, Clarisonic for hair and skin care). In Electronics, the list is dominated by the Apple ecosystem (iPod, iPad, iPhone), Sony, and audio manufacturers (Sennheiser, RCA).

---

### 7.2 Extraction with Regex

Six patterns were applied to the `review_body` field in lowercase to capture structural information not recognized by NER:

| Pattern | Occurrences | Most frequent examples |
|---|---:|---|
| Duration | 1,480 | `2 weeks`, `2 months`, `6 months`, `2 years`, `3 months` |
| Price ($) | 1,316 | `$10`, `$20`, `$100`, `$50`, `$30` |
| Memory/Storage | 221 | `8gb`, `4gb`, `32gb`, `16gb`, `2gb` |
| Resolution | 69 | `1080p`, `720p`, `4k` |
| USB | 12 | `usb 2.0`, `usb 3.0`, `usb3` |
| SPF | 8 | `spf 15`, `spf 30`, `spf 50` |

**Duration** is the most frequent pattern (1,480 occurrences), revealing that reviewers extensively describe usage time before giving an opinion — "*stopped working after 2 weeks*", "*worked great for 6 months*". This pattern is an indirect proxy for perceived product durability and the most recurrent argument in both positive and negative reviews.

**Price** appears in 1,316 contexts, confirming that cost-benefit comparison is central to the review discourse. The dominant price ranges ($10–$100) coincide with the average ticket for both categories.

**SPF** is almost exclusive to Beauty (sunscreen products and foundations with SPF), validating that regex patterns capture domain-specific vocabulary that spaCy's generic NER ignores.

---

### 7.3 Normalization with Levenshtein Distance

Levenshtein distance was applied to ORG entities with frequency ≥ 3 to merge orthographic variants before graph construction. Two entities are merged if the edit distance is ≤ 2 and the length difference is ≤ 2.

**200 variants were normalized.** Examples of correct merges:

| Variant | Canonical form | Justification |
|---|---|---|
| `Ipod`, `IPOD` | `iPod` | Capitalization variations |
| `sony`, `SONY` | `Sony` | Lowercase/uppercase vs. original |

**Identified limitation with greatest impact:** the expanded corpus (10,000 reviews) more clearly exposes false positives from the distance ≤ 2 criterion for short acronyms:

| Merged variant | Canonical (incorrect) | Problem |
|---|---|---|
| `iPad` (68x) | `iPod` (334x) | Distinct Apple products |
| `LCD` (46x) | `RCA` (84x) | Distinct technologies |
| `HP` (29x) | `IR` (43x) | Unrelated brands |
| `JVC` (28x) | `DAC` (29x) | Brand merged with technical acronym |
| `MAC` (26x) | `DAC` (29x) | Ambiguous acronym: MAC Cosmetics (Beauty), Mac (Apple), or network address — merged with audio converter |
| `UPS` (25x) | `USB` (206x) | Ambiguous acronym: UPS (carrier), UPS (uninterruptible power supply) — merged with connectivity protocol |

These merges are semantically incorrect. The mitigation would be to impose a minimum length of 5 characters before applying Levenshtein, excluding 3–4 letter acronyms that are particularly prone to collisions by low edit distance.

---

### 7.4 Entity Co-occurrence Graph

#### Construction

The graph was built from pairs of ORG and PRODUCT entities that co-occur in the same review, after Levenshtein normalization:

- **Nodes:** entities with frequency ≥ 3 in the ORG+PRODUCT vocabulary (80 candidates)
- **Edges:** co-occurrence in the same review; weight = number of reviews with both entities
- **Filtering:** edges with weight < 2 removed; isolated nodes discarded

**Resulting graph: 65 nodes and 210 edges**

#### Degree centrality

| Entity | Degree centrality | Domain |
|---|:---:|---|
| amazon | 0.672 | Both |
| ipod | 0.484 | Electronics |
| sony | 0.453 | Electronics |
| usb | 0.438 | Both |
| rca | 0.359 | Both |
| dac | 0.359 | Both |
| asin | 0.234 | Both |
| apple | 0.234 | Electronics |
| lot | 0.219 | Both |
| iphone | 0.203 | Electronics |

#### Betweenness centrality

| Entity | Betweenness | Domain |
|---|:---:|---|
| amazon | 0.346 | Both |
| ipod | 0.208 | Electronics |
| sony | 0.178 | Electronics |
| rca | 0.096 | Both |
| usb | 0.088 | Both |
| radio shack | 0.073 | Electronics |
| buy | 0.070 | Both |
| xbox | 0.050 | Electronics |

#### Detected communities

The greedy modularity algorithm identified **5 communities**:

| Community | Nodes | Interpretation |
|:---:|---|---|
| 1 | amazon, buy, panasonic, roku, amazon.com, pioneer (23 nodes) | Purchase context and generalist brands |
| 2 | ipod, usb, rca, apple, iphone, samsung (21 nodes) | Apple ecosystem + peripherals |
| 3 | sony, dac, asin, lot, ir, sennheiser (15 nodes) | Sony/high-fidelity audio ecosystem |
| 4 | apple tv, logitech, hdcp, mondo (4 nodes) | Streaming and connectivity devices |

#### Analytical question: which entities bridge domains?

**Amazon** remains the most central entity (degree 0.672; betweenness 0.346), confirming the pattern already described: it is a purchase context entity, not a product entity, and therefore connects both domains.

**iPod** (betweenness 0.208) surpasses USB as the second largest bridge, reflecting that iPod is referenced in comparisons with a wide variety of compatible accessories and products. **Sony** (betweenness 0.178) acts as a hub for the high-fidelity audio cluster.

**Radio Shack** (betweenness 0.073) appears as a surprising bridge — it is an electronics retailer that reviewers cite when comparing where to buy or find parts, functioning as a second purchase context node in the graph.

**Beauty** entities (braun, fuze) have very low degree and sit at the periphery of the graph — Beauty reviewers co-mention brands far less frequently than Electronics reviewers, where technical compatibility comparisons between products are structurally more common.

---

## 8. Final Synthesis

### 8.1 What the pipeline revealed about the corpus

This project applied a complete NLP pipeline over 200,000 Amazon product reviews in the Beauty and Electronics categories. The results from each section converged into a coherent set of findings about the language of consumer reviews.

**3-star reviews are the central problem of the corpus.** This pattern emerged independently in three distinct sections: VADER classified 74.9% of 3★ reviews as positive; Naive Bayes achieved an F1 of 0.224 for that class; Logistic Regression reached 0.364. The phenomenon has a consistent linguistic explanation — reviewers who give an average rating tend to use positive vocabulary to describe product qualities before exposing limitations, and both lexical methods and supervised models are dominated by the first part of the review. This is not a problem with the models; it is a property of the language of ambivalent evaluation.

**The two domains have distinct and complementary linguistic profiles.** TF-IDF analysis confirmed that *hair*, *skin*, and *smell* are discriminative of Beauty, while *sound*, *headphone*, *cable*, and *speaker* identify Electronics. NER reinforced this separation: Beauty cites grooming and personal care brands (Gillette, Braun, Conair); Electronics is dominated by audio manufacturers and digital ecosystems (Sony, Apple, Logitech). The co-occurrence graph formalized this contrast into 5 structurally separate communities.

**Durability is the most cited dimension in reviews.** The regex "duration" pattern was the most frequent (1,480 occurrences in 10,000 reviews), surpassing prices (1,316) and technical specifications. Expressions like *"stopped working after 2 weeks"* and *"still working after 6 months"* appear consistently and function as the central argument for recommendation or rejection — more so than aesthetic or functional product characteristics.

**Amazon dominates the graph as a context entity, not a product entity.** With degree centrality of 0.672 and betweenness of 0.346, Amazon is the most connected entity in the corpus. This result reveals that reviewers write about the purchase experience (price, returns, delivery) as much as about the product itself — which implies that any entity analysis in this corpus needs to distinguish product entities from transactional context entities.

---

### 8.2 Comparative performance of techniques

| Technique | Application | Key result |
|---|---|---|
| TF-IDF + bigrams | Vector representation | 30,000 features; 74.7% bigrams; clear lexical separation between domains |
| Cosine search | Information retrieval | Domain-specific queries return 100% from the correct domain; generic queries return mixed results |
| t-SNE over LSA | Visualization | Clear visual separation by category; overlap in 2–4★ classes anticipated classifier difficulty |
| VADER | Lexical sentiment | Global agreement 54.5%; effective for extremes (4★: 89.2%; 5★: 93.1%); fails for ambivalent reviews (3★: 3.2%) |
| Naive Bayes | Supervised classification | Accuracy 0.697; F1 macro 0.585; fast but weak on neutral class |
| Logistic Regression | Supervised classification | Accuracy 0.730; F1 macro 0.654; best on all metrics |
| NER spaCy | Entity extraction | 24,630 entities in 10,000 reviews; ORG dominates; PRODUCT underrepresented by the `sm` model |
| Regex | Structural extraction | Duration (1,480) and price (1,316) lead; captures patterns NER ignores: SPF, technical specifications |
| Levenshtein | Normalization | 200 variants merged; effective for capitalization and typos; severe false positives for short acronyms |
| NetworkX graph | Structured knowledge | 65 nodes, 210 edges, 5 communities; reveals product ecosystems and context entities |

---

### 8.3 Limitations and possible extensions

**Main limitation: the neutral class.** The F1 of 0.364 for the `neutral` class (3★ reviews) is the most critical performance ceiling in the pipeline. A natural extension would be to train a binary classifier (negative vs. positive) excluding 3★ reviews, or to explore models that capture sequential context — LSTM or BERT fine-tuning over the corpus — where the compositional structure of ambivalent sentences can be learned.

**Levenshtein for short acronyms.** With 200 normalized variants, the distance ≤ 2 criterion produced severe false positives — `iPad`→`iPod`, `MAC`→`DAC`, `UPS`→`USB` — because 3–4 letter acronyms collide easily by edit distance. The solution is to impose a minimum length of 5 characters before applying Levenshtein.

**Graph dominated by Electronics.** Of the 5 detected communities, 3 are exclusively Electronics (Apple ecosystem, Sony/audio, purchase context) and Beauty entities sit at the periphery. An extension would be to build separate graphs per category to reveal the internal relationships of the Beauty domain, where brand co-occurrences are less frequent but potentially more informative about ingredient and formulation preferences.

**Temporal coverage.** The corpus covers 1999–2015, with 65% of reviews concentrated in 2012–2015. Products and brands mentioned reflect this period — there is no coverage of categories such as *smart home*, *wearables*, or streaming services that dominated the second half of the 2010s. Results should be interpreted within this temporal context.

---

### 8.4 Conclusion for non-technical stakeholders

**What this project delivers in practice:** a system capable of reading a product review and automatically determining whether it is positive, negative, or mixed, with an accuracy of 73.0%. For a catalog with thousands of new products per week, this enables automatic feedback triage without manual reading.

**What the text reveals beyond the star rating:** reviewers communicate more about *durability* than about any other dimension — "stopped working after 2 weeks" is the most recurrent argument in negative reviews from both categories. Companies that monitor this pattern can identify quality problems before they are reflected in rating averages.

**The Electronics and Beauty boundary in consumer discourse:** the two domains have vocabularies so distinct that a model trained on the text can distinguish them with high confidence. The only relevant overlap occurs in the purchase context — Amazon, price, returns — which is transversal to any category and does not reflect the product experience itself.
