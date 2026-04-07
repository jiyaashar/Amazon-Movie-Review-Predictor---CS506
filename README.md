# CS506 Spring 2026 — Applied Midterm

**Kaggle Public RMSE: 0.697 | Best Rank: #13**

## How to Run

**Python 3.11+** required. All libraries are standard scikit-learn — no deep learning or boosting.

```bash
python3 -m venv venv
source venv/bin/activate      # On Mac/Linux
make install                   # pip install -r requirements.txt

# Place train.csv, test.csv, sample.csv from Kaggle in this directory
make run                       # python predict.py
# Upload the generated submission.csv to Kaggle

# To regenerate the plots below:
python visualize.py
```

---

## Process: How I Got My Best Result

### Step 1: Understanding the Data

The dataset contains ~140K Amazon movie reviews. 126K have star ratings (1–5), and ~14K have ratings removed — those are what we predict. Kaggle scores predictions using RMSE (root mean squared error), which means being close to the true score matters more than getting it exactly right.

**Key observations from exploration:**

The score distribution is heavily skewed — 53% of reviews are 5 stars, while 1-star and 2-star reviews each make up only about 6%.

![Score Distribution](plots/1_score_distribution.png)

Negative reviews tend to be longer — people write more when they're upset. This means text length is a useful feature:

![Text Length by Score](plots/2_text_length_by_score.png)

Users have consistent biases. Some reviewers are harsh (average around 2 stars), others are generous (always give 5). This is a recommender-system insight from the collaborative filtering lecture:

![User Bias Distribution](plots/3_user_bias.png)

Products also have consistent scores — some are universally loved, others universally disliked:

![Product Bias Distribution](plots/4_product_bias.png)

I checked user/product overlap between train and test: **70% of test users** and **89% of test products** appear in the training data, so bias features are useful for most predictions.

---

### Step 2: Finding Key Features

I added features one at a time and only kept each one if it reduced RMSE on a held-out validation set. This is the incremental feature validation approach from the TA midterm review slides.

![Feature Ablation](plots/7_ablation.png)

**Text Features — TF-IDF (Term Frequency–Inverse Document Frequency):**

TF-IDF converts review text into numbers. Each review becomes a vector where each dimension represents a word or phrase, weighted by how important it is. A word like "amazing" that appears in one review but rarely across all reviews gets a high weight. A word like "the" that appears everywhere gets essentially zero weight.

I used **three separate TF-IDF vectorizers** to capture different signals:

1. **Lowercase word TF-IDF** (100K features): Standard approach. Unigrams ("great"), bigrams ("great movie"), and trigrams ("waste of time"). Trigrams were important — "not good" and "not bad" have very different meanings that unigrams miss.

2. **Case-sensitive word TF-IDF** (100K features): Same settings but `lowercase=False`. This preserves capitalization patterns — "AMAZING" signals stronger emotion than "amazing". The TA slides specifically mentioned that lowercasing can lose important sentiment information.

3. **Character n-gram TF-IDF** (50K features): Instead of words, this looks at character sequences of length 2–6. It catches emphasis through repeated letters ("awfullll"), misspellings, and subword patterns. The TA recommended exploring character-level TF-IDF.

**Text combination strategy:** The summary text is repeated 3 times before concatenating with the review body (`summary + summary + summary + text + summary`). Summaries are short but highly informative — "Terrible movie" or "Best film ever" — and without repetition their signal gets drowned out by the longer body text in TF-IDF weighting.

TF-IDF parameters (selected via grid search on holdout validation):
- `max_features=100000` — top 100K most informative terms
- `ngram_range=(1,3)` — unigrams + bigrams + trigrams
- `min_df=5` — ignore words in fewer than 5 reviews (too rare = noise)
- `max_df=0.9` — ignore words in >90% of reviews (too common = uninformative)
- `stop_words="english"` — remove "the", "and", "is" etc.
- `sublinear_tf=True` — use log(1 + count) instead of raw count

**Numeric Features (10 total):**

| Feature | Why It Helps |
|---------|-------------|
| User average score | Harsh vs generous reviewer (recommender bias) |
| Product average score | Universally loved vs hated product |
| User review count | Confidence in user average |
| Product review count | Confidence in product average |
| Helpfulness ratio | Helpful reviews may correlate with certain scores |
| Helpfulness numerator | Raw helpful vote count |
| Helpfulness denominator | Total votes on helpfulness |
| Text character length | Negative reviews tend to be longer |
| Word count | Similar signal to text length |
| Summary length | Very short summaries may indicate less effort |

**Data leakage prevention:** For user/product averages during training, I used leave-one-out encoding — when computing "User X's average score" for a specific review, that review's own score is excluded from the calculation. Without this, the model would partially see the answer during training (we discovered this issue early on when local RMSE was 0.55 but Kaggle was 0.98).

All numeric features are scaled with `StandardScaler` (mean=0, std=1) before combining with TF-IDF. This prevents large-valued features (text_len can be thousands) from dominating small-valued ones (TF-IDF is 0–1). The TA emphasized scaling each feature block separately before combining.

---

### Step 3: Selecting the Model

Since the evaluation metric is RMSE, I treated this as a **regression problem** rather than classification. Predicting 4.3 when the answer is 5 gives RMSE contribution of 0.7, much better than predicting 1 (RMSE contribution of 4.0). Continuous predictions minimize RMSE better than rounding to integers.

I tested multiple models from the course:

| Model | Local RMSE | Notes |
|-------|-----------|-------|
| Multinomial Naive Bayes | 1.287 | Feature independence assumption too strong |
| Logistic Regression | 0.866 | Classification approach, worse for RMSE metric |
| LinearSVR | 0.784 | Underperformed Ridge on this sparse text data |
| Ridge Regression (alone) | 0.731 | Strong baseline — handles high-dimensional TF-IDF well |
| **Ridge + Random Forest stacking** | **0.700** | **Best — RF learns non-linear corrections** |

**Why stacking works:** Ridge Regression is a linear model. It can learn "if word X appears, add 0.3 to the score" but it can't capture interactions. For example, a harsh reviewer (user_avg = 2.0) writing positive text ("loved it!") creates a conflict — Ridge averages these signals linearly. Random Forest can learn non-linear rules like "when Ridge predicts 4.5 but user_avg is low, adjust down."

The stacking architecture:
- **Stage 1 — Ridge (alpha=5):** Processes the full 250K feature space (TF-IDF + numeric). Outputs a single prediction per review.
- **Stage 2 — Random Forest (500 trees, depth=15):** Takes Ridge's prediction plus the 10 numeric features (11 inputs total) and learns corrections.

Random Forest is an ensemble of decision trees using **bagging** (bootstrap aggregating) — NOT boosting. Each tree is trained on a random subset of the data and random subset of features, then predictions are averaged. This is a fundamentally different technique from boosting.

---

### Step 4: Assumptions

- Star ratings are ordinal — being numerically close matters, so regression is better than classification for RMSE
- Summary text carries more sentiment per word than body text (hence 3x repetition)
- User and product review biases are stable enough to generalize from training to test data
- Capitalization and character-level patterns carry sentiment information beyond word content
- The public leaderboard (70% of test data) is representative of the private leaderboard (30%)

---

### Step 5: Tuning Model Parameters

All tuning was done on local validation sets, NOT by submitting to Kaggle.

**TF-IDF parameters** (grid search on 80/20 holdout):
- `max_features`: tested 30K, 50K, 80K, 100K → 100K best
- `ngram_range`: (1,2) vs (1,3) → trigrams helped (0.781 → 0.753)
- `min_df`: 3 vs 5 → no significant difference
- `max_df`: 0.9 vs 0.95 → no significant difference
- `lowercase`: True vs False vs both stacked → stacking both best
- `char ngram_range`: (2,4), (3,5), (2,6), (3,6) → (2,6) best
- Summary repetition: 1x, 2x, 3x, 4x → 3x optimal

**Ridge alpha** (holdout validation across [0.1, 0.5, 1, 3, 5, 10, 50, 100]):
- alpha=5 gave lowest validation RMSE

**Random Forest** (holdout validation):
- `n_estimators`: 200 vs 500 vs 1000 → 500 (diminishing returns after)
- `max_depth`: 10, 12, 15, 20, None → 15 best

---

### Step 6: Validating the Model

I used three validation approaches:

1. **Stratified 80/20 holdout splits** for quick parameter searches. Stratified to preserve the class distribution (important since the data is skewed toward 5-star reviews).

2. **5-fold cross-validation** before every Kaggle submission. All 5 folds had to be consistent (low standard deviation) before I'd submit.

3. **Local-vs-Kaggle comparison** to check for overfitting. Once I fixed data leakage (leave-one-out encoding), local CV and Kaggle public score matched within ±0.005 every time.

![CV Stability](plots/9_cv_stability.png)

Final model 5-fold CV: **0.700 ± 0.005**  
Kaggle public: **0.697**

The close match means the model generalizes well and should hold on the private leaderboard.

---

### What Was Tried and Discarded

| Approach | Result | Why Discarded |
|----------|--------|---------------|
| Low Ridge alpha (0.1–1) | Local 0.55, Kaggle 0.98 | Massive overfitting — model memorized training data |
| SVD dimensionality reduction | 0.999 on Kaggle | Compressed TF-IDF too much, lost critical signal |
| User/product score std features | Local 0.74, Kaggle 0.77 | Data leakage — std wasn't computed leave-one-out |
| Blending Ridge + Naive Bayes | 0.76+ | NB too weak, dragged down the blend |
| Blending Ridge + LogisticRegression | 0.73+ | No improvement over Ridge alone |
| Separate TF-IDF for summary vs text | 0.76 | Combined approach captured cross-feature patterns better |

---

### Model Progression

![Model Progression](plots/8_model_progression.png)

| Version | Key Changes | Kaggle RMSE |
|---------|-------------|-------------|
| v1 | Ridge + word TF-IDF bigrams + user/product bias | 0.781 |
| v2 | + trigrams + summary repeated 3x | 0.753 |
| v3 | + helpfulness + text length + review counts | 0.753 |
| v4 (best) | + char TF-IDF + case-sensitive TF-IDF + RF stacking | 0.697 |

Each version's code is preserved in the `versions/` directory.

---

## Files

| File | Purpose |
|------|---------|
| `predict.py` | Final pipeline — run this to generate submission.csv |
| `visualize.py` | Generates all plots referenced in this README |
| `versions/predict_v1.py` | Version 1: Ridge + bigrams (RMSE 0.781) |
| `versions/predict_v2.py` | Version 2: + trigrams (RMSE 0.753) |
| `versions/predict_v3.py` | Version 3: + numeric features (RMSE 0.753) |
| `versions/predict_v4.py` | Version 4: + char TF-IDF + RF stacking (RMSE 0.697) |
| `requirements.txt` | Python dependencies |
| `Makefile` | `make install` / `make run` |
