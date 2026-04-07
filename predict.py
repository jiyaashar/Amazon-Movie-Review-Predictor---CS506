"""v1: Ridge on TF-IDF + user/product bias (NO leave-one-out). Kaggle: 0.981"""
import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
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

    tfidf = TfidfVectorizer(max_features=100000, ngram_range=(1,2), min_df=3, max_df=0.95,
        stop_words="english", sublinear_tf=True, dtype=np.float32)
    X_train_tfidf = tfidf.fit_transform(labeled["combined_text"].values)
    X_test_tfidf = tfidf.transform(predict_df["combined_text"].values)

    y = labeled["Score"].values
    global_mean = y.mean()
    # BUG: no leave-one-out — causes data leakage
    user_means = labeled.groupby("UserId")["Score"].mean()
    product_means = labeled.groupby("ProductId")["Score"].mean()
    train_numeric = np.column_stack([
        labeled["UserId"].map(user_means).fillna(global_mean).values,
        labeled["ProductId"].map(product_means).fillna(global_mean).values,
    ])
    test_numeric = np.column_stack([
        predict_df["UserId"].map(user_means).fillna(global_mean).values,
        predict_df["ProductId"].map(product_means).fillna(global_mean).values,
    ])
    scaler = StandardScaler()
    train_numeric = scaler.fit_transform(train_numeric)
    test_numeric = scaler.transform(test_numeric)

    X_train = hstack([X_train_tfidf, csr_matrix(train_numeric)], format="csr")
    X_test = hstack([X_test_tfidf, csr_matrix(test_numeric)], format="csr")

    # BUG: alpha too low — overfits on 100K features
    model = Ridge(alpha=5)
    model.fit(X_train, y)
    y_pred = np.clip(model.predict(X_test), 1, 5)
    submission = test_ids.copy()
    submission["Score"] = y_pred
    submission.to_csv("submission.csv", index=False)
    print(f"Saved submission.csv ({len(submission)} rows)")

if __name__ == "__main__":
    main()
