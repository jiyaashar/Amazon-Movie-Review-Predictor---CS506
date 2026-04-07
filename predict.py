"""v3: SVD only (removed raw TF-IDF). Kaggle: 1.000"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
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
        d["combined_text"] = d["Summary"] + " " + d["Text"] + " " + d["Summary"]
    predict_df = to_predict[to_predict["Id"].isin(test_ids["Id"])].copy()
    predict_df = predict_df.set_index("Id").loc[test_ids["Id"]].reset_index()

    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1,2), min_df=5, max_df=0.9,
        stop_words="english", sublinear_tf=True, dtype=np.float32)
    X_train_tfidf = tfidf.fit_transform(labeled["combined_text"].values)
    X_test_tfidf = tfidf.transform(predict_df["combined_text"].values)

    svd = TruncatedSVD(n_components=300, random_state=42)
    X_train_svd = svd.fit_transform(X_train_tfidf)
    X_test_svd = svd.transform(X_test_tfidf)
    svd_scaler = StandardScaler()
    X_train_svd = svd_scaler.fit_transform(X_train_svd)
    X_test_svd = svd_scaler.transform(X_test_svd)

    y = labeled["Score"].values
    global_mean = y.mean()
    user_means = labeled.groupby("UserId")["Score"].mean()
    product_means = labeled.groupby("ProductId")["Score"].mean()
    train_bias = np.column_stack([
        labeled["UserId"].map(user_means).fillna(global_mean).values,
        labeled["ProductId"].map(product_means).fillna(global_mean).values,
    ])
    test_bias = np.column_stack([
        predict_df["UserId"].map(user_means).fillna(global_mean).values,
        predict_df["ProductId"].map(product_means).fillna(global_mean).values,
    ])
    bias_scaler = StandardScaler()
    train_bias = bias_scaler.fit_transform(train_bias)
    test_bias = bias_scaler.transform(test_bias)

    X_train = np.hstack([X_train_svd, train_bias])
    X_test = np.hstack([X_test_svd, test_bias])

    model = Ridge(alpha=0.01)
    model.fit(X_train, y)
    y_pred = np.clip(model.predict(X_test), 1, 5)
    submission = test_ids.copy()
    submission["Score"] = y_pred
    submission.to_csv("submission.csv", index=False)

if __name__ == "__main__":
    main()
