# Exploratory Data Analysis (EDA)

**Dataset:** Amazon US Customer Reviews — Beauty and Electronics  
**Sample:** 200,000 reviews (20,000 per star rating per category)  
**Period covered:** July 1999 to August 2015

---

## 1. Sample Overview

| Metric | Value |
|---|---|
| Total reviews | 200,000 |
| Categories | Beauty, Electronics |
| Reviews per category | 100,000 each |
| Reviews per star rating (per category) | 20,000 each |
| Period | 1999-07-01 → 2015-08-31 |
| Duplicates (review_id) | 0 |
| Relevant nulls | 1 in `product_title`, 5 in `review_headline` |

The sample is perfectly balanced by design — stratified reservoir sampling by `star_rating`, as documented in the report. Data quality is high: no duplicates and negligible null values.

---

## 2. Rating Distribution

![Rating Distribution](eda_images/01_rating_distribution.png)

By construction, each class has exactly 20,000 reviews in both categories. This uniformity is intentional and contrasts with the original dataset, where approximately 55–60% of reviews have 5 stars.

---

## 3. Review Length

### 3.1 How length was measured

Word count was calculated by splitting raw text on whitespace (`split()`). This is an **approximation**, not linguistic tokenization. In practice, "don't" counts as 1 word, "product." counts as 1 (period included), and "state-of-the-art" counts as 1. NLTK tokenization would break these cases into multiple tokens.

For EDA purposes, this approximation is sufficient — the goal is to compare relative length across categories and rating classes, not to obtain exact token counts. Precise counts will come at the preprocessing stage.

### 3.2 General statistics

| Category | Mean (words) | Median | Std | Maximum |
|---|---:|---:|---:|---:|
| Beauty | 96.2 | 71 | 85.0 | 4,098 |
| Electronics | 126.5 | 84 | 146.4 | 7,740 |
| **Overall** | **111.3** | **77** | — | **7,740** |

![Length Distribution](eda_images/02_word_count_distribution.png)

Two patterns stand out:

- **Electronics produces longer reviews**: median 84 words vs. 71 in Beauty, and a much longer tail (max 7,740 vs. 4,098). Electronics reviews tend to describe technical specifications and usage scenarios, which naturally generates longer text.
- **Right-skewed distribution in both**: the mean is considerably higher than the median (96 vs. 71 in Beauty; 127 vs. 84 in Electronics), revealing a tail of very long reviews that pull the mean upward. The median is the most representative measure of typical length.

### 3.2 Length by star rating

| Stars | Beauty (median) | Electronics (median) |
|:---:|---:|---:|
| 1★ | 71 | 78 |
| 2★ | 71 | 88 |
| 3★ | 71 | 89 |
| 4★ | 74 | 89 |
| 5★ | 69 | 77 |

![Length by Rating](eda_images/03_wordcount_by_rating.png)

Length varies little across rating classes, but there is a subtle pattern: 2- and 3-star reviews tend to be slightly longer in Electronics. A reasonable hypothesis is that mixed opinions require more text to justify ambivalence — the consumer needs to explain what worked and what did not.

---

## 4. Temporal Evolution

![Reviews per Year](eda_images/04_reviews_by_year.png)

| Period | Observation |
|---|---|
| 1999–2006 | Very low volume, especially Beauty |
| 2007–2011 | Consistent growth in both categories |
| 2012–2014 | Sharp acceleration; Beauty peak in 2014 (27,160 reviews) |
| 2015 | Partial data (through August) |

Electronics has a larger historical presence at the start of the period (Amazon began as a bookstore and quickly expanded to electronics), while Beauty becomes the dominant category by volume from 2013 onward. The growth of both reflects the overall expansion of US e-commerce during the 2010s.

> **Note for analysis:** the concentration of reviews in the 2012–2015 window (~65% of the sample) means the corpus primarily reflects the language and products of that era.

---

## 5. Verified Purchases

| Category | Verified | Not verified | % Verified |
|---|---:|---:|---:|
| Beauty | 72,424 | 27,576 | 72.4% |
| Electronics | 73,597 | 26,403 | 73.6% |
| **Total** | **146,021** | **53,979** | **73.0%** |

Approximately 73% of reviews correspond to purchases verified by Amazon. This level is consistent with the literature — verified reviews tend to be more credible and are frequently used as a quality filter in sentiment analysis studies.

---

## 6. Review Helpfulness (Helpful Votes)

Of all reviews, **60.8% received at least one** "helpful" vote. The table below shows the average helpful ratio (helpful votes / total votes) per star rating:

| Stars | Beauty | Electronics |
|:---:|---:|---:|
| 1★ | 0.507 | 0.436 |
| 2★ | 0.423 | 0.383 |
| 3★ | 0.405 | 0.386 |
| 4★ | 0.400 | 0.409 |
| 5★ | 0.454 | 0.404 |

![Helpful Ratio](eda_images/05_helpful_ratio.png)

1-star reviews have the highest helpful ratio in both categories — readers find it more useful to read about negative experiences before purchasing. This pattern is well documented in the online consumer behavior literature.

---

## 7. Vocabulary by Category

### 7.1 Most frequent words

![Top Words](eda_images/06_top_words.png)

**Beauty — top 10:** product, hair, like, use, one, skin, would, get, used, good

**Electronics — top 10:** sound, one, would, good, use, like, get, great, quality, headphones

**How the count was done:** the text of each review was lowercased and all sequences of 3 or more letters were extracted via regex (`[a-z]{3,}`). Words present in the NLTK stopwords list were then removed before counting frequencies.

This process explains why very common words like "the", "and", "is", or "to" do not appear — they are in the stopwords list and were discarded. "use" appears because, despite being a common word, it is **not part** of the standard NLTK stopwords list.

It is worth noting that this count was done on **raw text** — without lemmatization. This means "hair" and "hairs", or "use" and "used", are counted separately. After normalization (which includes lemmatization), these forms would be unified and the actual counts for each term would be higher. A more precise vocabulary analysis will be done after preprocessing.

The vocabulary differences between domains are clear: Beauty revolves around product attributes (hair, skin) and sensory experiences, while Electronics focuses on performance (sound, quality) and product categories (headphones). Generic words like "use", "like", and "get" appear in both lists, reinforcing the importance of techniques like TF-IDF to weight truly discriminative terms.

### 7.2 Vocabulary by sentiment: 1★ vs 5★

![Words by Sentiment](eda_images/07_words_sentiment.png)

The contrast between negative (1★) and positive (5★) reviews is visible in the vocabulary:

- **Negative reviews** tend to include evaluation words ("money", "back").
- **Positive reviews** tend to include recommendation and satisfaction words ("great", "love", "perfect").

This pattern is a positive signal for classification models — vocabulary carries discriminative information even before any feature engineering.

---

## 8. Average Word Length

| Category | Mean (chars/word) | Median |
|---|---:|---:|
| Beauty | 5.31 | 5.28 |
| Electronics | 5.42 | 5.40 |

Electronics shows slightly longer words, consistent with the use of technical terminology (specifications, model names, hardware jargon). The difference is small but may have an impact on tokenization metrics.

---

## 9. Data Quality

| Column | Nulls | % |
|---|---:|---:|
| `product_title` | 1 | ~0% |
| `review_headline` | 5 | ~0% |
| All others | 0 | 0% |

The corpus is virtually free of missing values in the columns relevant to NLP (`review_body`, `star_rating`, `product_category`). The 6 records with nulls are in secondary fields and do not affect the pipeline.

---

## 11. Summary

| Aspect | Finding |
|---|---|
| Balance | Perfect by design (20k/star/category) |
| Length | Median of 77 words globally; Electronics ~18% longer than Beauty |
| Temporal domain | Concentrated in 2012–2015; data before 2007 is residual |
| Verification | 73% of reviews are verified purchases |
| Helpfulness | Negative reviews (1★) are considered more helpful by readers |
| Vocabulary | Clearly distinct domains; discriminative signal visible before preprocessing |
| Quality | Zero duplicates, negligible nulls — corpus ready for preprocessing |
