"""v7: Summary 3x + 100K features + all numeric. Kaggle: 0.753"""
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import warnings
warnings.filterwarnings("ignore")

def main():
    df = pd.read_csv("train.csv")
    test_ids = pd.read_csv("test.csv")
    labeled = df[df["Score"].notna()].copy()
    to_predict = df[df["Score"].isna()].copy()
    for d in [labeled, to_predict]:
        d["Summary"] = d["Summary"].fillna("")
        d["Text"] = d["Text"].fillna("")
        d["combined_text"] = d["Summary"] + " " + d["Summary"] + " " + d["Summary"] + " " + d["Text"] + " " + d["Summary"]
    predict_df = to_predict[to_predict["Id"].isin(test_ids["Id"])].copy()
    predict_df = predict_df.set_index("Id").loc[test_ids["Id"]].reset_index()

    tfidf = TfidfVectorizer(max_features=100000, ngram_range=(1,3), min_df=5, max_df=0.9,
        stop_words="english", sublinear_tf=True, dtype=np.float32)
    X_train_tfidf = tfidf.fit_transform(labeled["combined_text"].values)
    X_test_tfidf = tfidf.transform(predict_df["combined_text"].values)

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

    X_train = hstack([X_train_tfidf, csr_matrix(train_numeric)], format="csr")
    X_test = hstack([X_test_tfidf, csr_matrix(test_numeric)], format="csr")

    model = Ridge(alpha=3)
    model.fit(X_train, y)
    y_pred = np.clip(model.predict(X_test), 1, 5)
    submission = test_ids.copy()
    submission["Score"] = y_pred
    submission.to_csv("submission.csv", index=False)

if __name__ == "__main__":
    main()
