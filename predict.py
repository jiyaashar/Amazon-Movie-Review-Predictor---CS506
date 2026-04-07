"""
CS506 Spring 2026 Applied Midterm - FINAL VERSION
Ridge + RandomForest stacking (bagging, not boosting)
Kaggle Public: 0.697 | Private: 0.709
"""
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings("ignore")

def main():
    print("Loading data...")
    df = pd.read_csv("train.csv")
    test_ids = pd.read_csv("test.csv")
    labeled = df[df["Score"].notna()].copy()
    to_predict = df[df["Score"].isna()].copy()

    for d in [labeled, to_predict]:
        d["Summary"] = d["Summary"].fillna("")
        d["Text"] = d["Text"].fillna("")
        d["combined_text"] = (d["Summary"] + " " + d["Summary"] + " " +
            d["Summary"] + " " + d["Text"] + " " + d["Summary"])

    predict_df = to_predict[to_predict["Id"].isin(test_ids["Id"])].copy()
    predict_df = predict_df.set_index("Id").loc[test_ids["Id"]].reset_index()

    # Three TF-IDF vectorizers
    print("TF-IDF (lowercase words)...")
    tfidf_lower = TfidfVectorizer(max_features=100000, ngram_range=(1,3), min_df=5,
        max_df=0.9, stop_words="english", sublinear_tf=True, lowercase=True, dtype=np.float32)
    X_train_lower = tfidf_lower.fit_transform(labeled["combined_text"].values)
    X_test_lower = tfidf_lower.transform(predict_df["combined_text"].values)

    print("TF-IDF (case-sensitive words)...")
    tfidf_upper = TfidfVectorizer(max_features=100000, ngram_range=(1,3), min_df=5,
        max_df=0.9, stop_words="english", sublinear_tf=True, lowercase=False, dtype=np.float32)
    X_train_upper = tfidf_upper.fit_transform(labeled["combined_text"].values)
    X_test_upper = tfidf_upper.transform(predict_df["combined_text"].values)

    print("TF-IDF (character n-grams)...")
    tfidf_char = TfidfVectorizer(analyzer="char_wb", max_features=50000, ngram_range=(2,6),
        min_df=5, max_df=0.9, sublinear_tf=True, dtype=np.float32)
    X_train_char = tfidf_char.fit_transform(labeled["combined_text"].values)
    X_test_char = tfidf_char.transform(predict_df["combined_text"].values)

    # Numeric features with leave-one-out bias encoding
    print("Numeric features...")
    y = labeled["Score"].values
    global_mean = y.mean()
    user_sum = labeled.groupby("UserId")["Score"].transform("sum")
    user_count = labeled.groupby("UserId")["Score"].transform("count")
    train_user_avg = np.where(user_count > 1, (user_sum - y) / (user_count - 1), global_mean)
    product_sum = labeled.groupby("ProductId")["Score"].transform("sum")
    product_count = labeled.groupby("ProductId")["Score"].transform("count")
    train_product_avg = np.where(product_count > 1, (product_sum - y) / (product_count - 1), global_mean)

    user_means = labeled.groupby("UserId")["Score"].mean()
    product_means = labeled.groupby("ProductId")["Score"].mean()
    test_user_avg = predict_df["UserId"].map(user_means).fillna(global_mean).values
    test_product_avg = predict_df["ProductId"].map(product_means).fillna(global_mean).values
    user_counts_map = labeled.groupby("UserId")["Score"].count()
    product_counts_map = labeled.groupby("ProductId")["Score"].count()

    train_help_num = labeled["HelpfulnessNumerator"].fillna(0).values
    train_help_den = labeled["HelpfulnessDenominator"].fillna(0).values
    train_help_ratio = np.where(train_help_den > 0, train_help_num / train_help_den, 0.0)
    test_help_num = predict_df["HelpfulnessNumerator"].fillna(0).values
    test_help_den = predict_df["HelpfulnessDenominator"].fillna(0).values
    test_help_ratio = np.where(test_help_den > 0, test_help_num / test_help_den, 0.0)

    train_text_len = labeled["Text"].str.len().values
    train_word_count = labeled["Text"].str.split().str.len().fillna(0).values
    train_summary_len = labeled["Summary"].str.len().values
    test_text_len = predict_df["Text"].str.len().values
    test_word_count = predict_df["Text"].str.split().str.len().fillna(0).values
    test_summary_len = predict_df["Summary"].str.len().values

    train_numeric = np.column_stack([train_user_avg, train_product_avg, train_help_ratio,
        train_text_len, train_word_count, train_summary_len,
        user_count.values, product_count.values, train_help_num, train_help_den])
    test_numeric = np.column_stack([test_user_avg, test_product_avg, test_help_ratio,
        test_text_len, test_word_count, test_summary_len,
        predict_df["UserId"].map(user_counts_map).fillna(0).values,
        predict_df["ProductId"].map(product_counts_map).fillna(0).values,
        test_help_num, test_help_den])

    scaler = StandardScaler()
    train_numeric = scaler.fit_transform(train_numeric)
    test_numeric = scaler.transform(test_numeric)

    X_train = hstack([X_train_lower, X_train_upper, X_train_char, csr_matrix(train_numeric)], format="csr")
    X_test = hstack([X_test_lower, X_test_upper, X_test_char, csr_matrix(test_numeric)], format="csr")
    print(f"Total features: {X_train.shape[1]}")

    # Stage 1: Ridge
    print("Stage 1: Ridge (alpha=5)...")
    ridge = Ridge(alpha=5)
    ridge.fit(X_train, y)
    ridge_pred_train = np.clip(ridge.predict(X_train), 1, 5)
    ridge_pred_test = np.clip(ridge.predict(X_test), 1, 5)

    # Stage 2: Random Forest (bagging, NOT boosting)
    print("Stage 2: Random Forest stacking...")
    stack_train = np.column_stack([ridge_pred_train, train_numeric])
    stack_test = np.column_stack([ridge_pred_test, test_numeric])
    rf = RandomForestRegressor(n_estimators=500, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(stack_train, y)

    y_pred = np.clip(rf.predict(stack_test), 1, 5)
    submission = test_ids.copy()
    submission["Score"] = y_pred
    submission.to_csv("submission.csv", index=False)
    print(f"\nSaved submission.csv ({len(submission)} rows)")
    print(f"  Mean: {y_pred.mean():.3f}, Std: {y_pred.std():.3f}")
    print("Done!")

if __name__ == "__main__":
    main()
